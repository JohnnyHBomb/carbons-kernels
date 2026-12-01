#pragma once
// SM 7.5 (Turing) ATen-Free Graph-Safe Attention & KV Cache Kernels:
//   1. Page-64 SageKVCache (smooth_k=True, per-page scale_v [num_pages, H_kv], 0 full-history V rescale)
//   2. Sink-Invariant Split-KV GQA Decode (fixed grid.y = MAX_SPLITS, VRAM DeviceDecodeState pos/seq_len)
//   3. Prefill SageAttention-2 (IMMA.8816 QK^T + IMMA.8816 PV, smooth_k=True, smooth_v=True + exact sinks)
//   4. Lossless SWA=128 BF16 Modulo-128 Ring-Buffer Decode & O(S * 128) Banded Prefill (+ exact sinks)

#include "../../common/csrc/sm75_graph_abi.cuh"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace carbons_sage_raw {

using carbons_graph_abi::BumpWorkspace;
using carbons_graph_abi::DeviceDecodeState;
using carbons_graph_abi::LOG2E_F32;
using carbons_graph_abi::RawDtype;
using carbons_graph_abi::UNINIT_SHIFT_SENTINEL;
using carbons_graph_abi::bf16_bits_to_f32;
using carbons_graph_abi::bits16_to_f32;
using carbons_graph_abi::exp2_clamped;
using carbons_graph_abi::fast_exp2f;
using carbons_graph_abi::fp16_bits_to_f32;
using carbons_graph_abi::i32_to_f32_22b;
using carbons_graph_abi::ldmatrix_x2;
using carbons_graph_abi::ldmatrix_x4;
using carbons_graph_abi::ldmatrix_x4_trans;
using carbons_graph_abi::mma_m16n8k8_f32;
using carbons_graph_abi::mma_m8n8k16_s32;
using carbons_graph_abi::store_typed_pair_f32;

constexpr int SAGE_PAGE_SIZE = 64;

struct PagedSageKVCacheView {
    const int32_t* page_table;  // [B_max, max_pages_per_seq]
    int8_t* k_int8;             // [num_pages, H_kv, 64, 64]
    float* scale_k;             // [num_pages, H_kv, 64]
    half* v_fp16;               // [num_pages, H_kv, 64, 64]
    float* scale_v;             // [num_pages, H_kv]  (per-page 2^E scale!)
    int32_t* shift_v;           // [num_pages, H_kv]  (per-page shift sentinel)
    float* mean_k;              // [B_max, H_kv, 64]  (frozen prefill channel mean)
    int num_pages;
    int max_pages_per_seq;
    int H_kv;
};

struct alignas(16) RawVec8U16 {
    uint16_t u[8];
};

// ---------------------------------------------------------------------------
// Device Helpers for Micro-Scaled V_fp16 & INT8 Q/K/P/V Packing
// ---------------------------------------------------------------------------

__device__ __forceinline__ int compute_bf16_min_safe_shift(uint16_t max_abs_bits) {
    if (max_abs_bits == 0u) {
        return UNINIT_SHIFT_SENTINEL;
    }
    int biased = static_cast<int>(max_abs_bits >> 7);
    int e_unbiased = (biased == 0) ? -126 : (biased - 127);
    int shift = e_unbiased - 15;
    return shift < -126 ? -126 : (shift > 113 ? 113 : shift);
}

__device__ __forceinline__ int compute_bf16_headroom_shift(uint16_t max_abs_bits) {
    if (max_abs_bits == 0u) {
        return UNINIT_SHIFT_SENTINEL;
    }
    int biased = static_cast<int>(max_abs_bits >> 7);
    int e_unbiased = (biased == 0) ? -126 : (biased - 127);
    int shift = e_unbiased - 13;
    return shift < -126 ? -126 : (shift > 113 ? 113 : shift);
}

__device__ __forceinline__ uint16_t vec8_bf16_max_abs(const RawVec8U16& v) {
    uint16_t m0 = max(static_cast<uint16_t>(v.u[0] & 0x7FFFu), static_cast<uint16_t>(v.u[1] & 0x7FFFu));
    uint16_t m1 = max(static_cast<uint16_t>(v.u[2] & 0x7FFFu), static_cast<uint16_t>(v.u[3] & 0x7FFFu));
    uint16_t m2 = max(static_cast<uint16_t>(v.u[4] & 0x7FFFu), static_cast<uint16_t>(v.u[5] & 0x7FFFu));
    uint16_t m3 = max(static_cast<uint16_t>(v.u[6] & 0x7FFFu), static_cast<uint16_t>(v.u[7] & 0x7FFFu));
    return max(max(m0, m1), max(m2, m3));
}

__device__ __forceinline__ uint4 convert_bf16vec8_to_fp16_scaled(const RawVec8U16& v, float inv_scale) {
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

__device__ __forceinline__ uint4 rescale_fp16vec8_f32(uint4 in_u4, float factor) {
    __half2 h0 = *reinterpret_cast<const __half2*>(&in_u4.x);
    __half2 h1 = *reinterpret_cast<const __half2*>(&in_u4.y);
    __half2 h2 = *reinterpret_cast<const __half2*>(&in_u4.z);
    __half2 h3 = *reinterpret_cast<const __half2*>(&in_u4.w);
    __half2 o0 = __floats2half2_rn(__low2float(h0) * factor, __high2float(h0) * factor);
    __half2 o1 = __floats2half2_rn(__low2float(h1) * factor, __high2float(h1) * factor);
    __half2 o2 = __floats2half2_rn(__low2float(h2) * factor, __high2float(h2) * factor);
    __half2 o3 = __floats2half2_rn(__low2float(h3) * factor, __high2float(h3) * factor);
    uint4 out;
    out.x = *reinterpret_cast<uint32_t*>(&o0);
    out.y = *reinterpret_cast<uint32_t*>(&o1);
    out.z = *reinterpret_cast<uint32_t*>(&o2);
    out.w = *reinterpret_cast<uint32_t*>(&o3);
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

__device__ __forceinline__ uint8_t quant_s8_elem(float x, float amax, float inv_s) {
    if (!(amax > 0.0f)) {
        return 0u;
    }
    float scaled = (amax < 1.0e-30f) ? ((x * 1.0e30f) * inv_s) : (x * inv_s);
    int q = __float2int_rn(scaled);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    return static_cast<uint8_t>(static_cast<int8_t>(q));
}

__device__ __forceinline__ uint2 pack_f32x8_to_s8x8(const float (&v)[8], float amax, float inv_s) {
    uint32_t lo =
        static_cast<uint32_t>(quant_s8_elem(v[0], amax, inv_s)) |
        (static_cast<uint32_t>(quant_s8_elem(v[1], amax, inv_s)) << 8) |
        (static_cast<uint32_t>(quant_s8_elem(v[2], amax, inv_s)) << 16) |
        (static_cast<uint32_t>(quant_s8_elem(v[3], amax, inv_s)) << 24);
    uint32_t hi =
        static_cast<uint32_t>(quant_s8_elem(v[4], amax, inv_s)) |
        (static_cast<uint32_t>(quant_s8_elem(v[5], amax, inv_s)) << 8) |
        (static_cast<uint32_t>(quant_s8_elem(v[6], amax, inv_s)) << 16) |
        (static_cast<uint32_t>(quant_s8_elem(v[7], amax, inv_s)) << 24);
    return make_uint2(lo, hi);
}

__device__ __forceinline__ uint32_t quant_p_u8_elem(float diff) {
    if (!(diff > -16.0f)) {
        return 0u;
    }
    float p = fast_exp2f(diff);
    int q = __float2int_rn(p * 127.0f);
    return static_cast<uint32_t>(max(0, min(127, q)));
}

template <int D_B16>
__device__ __forceinline__ int swiz_b16_offset(int row, int col_b16) {
    if constexpr (D_B16 == 64) {
        return row * 64 + (col_b16 ^ ((row & 7) << 3));
    } else {
        static_assert(D_B16 == 32);
        return row * 32 + (col_b16 ^ (((row >> 1) & 3) << 3));
    }
}

template <int D>
__device__ __forceinline__ int swiz_hd_offset(int row, int col) {
    return row * D + (col ^ ((row & 7) << 3));
}

__device__ __forceinline__ RawVec8U16 load_vec8_u16_aligned(const uint16_t* ptr) {
    RawVec8U16 v{};
    *reinterpret_cast<uint4*>(&v) = __ldg(reinterpret_cast<const uint4*>(ptr));
    return v;
}

// ===========================================================================
// 1. Page-64 SageKVCache Decode Append (GPU-Resident pos, Per-Page V Scale!)
// ===========================================================================
// Grid: (B * H_kv), Block: 64 threads (8 threads per 64-dim vector * 8 rows for page rescale)
template <bool SMOOTH_K>
__global__ __launch_bounds__(64) void sm75_paged_sage_kv_append_decode_kernel(
    const uint16_t* __restrict__ K_new,   // [B, H_kv, 64] BF16
    const uint16_t* __restrict__ V_new,   // [B, H_kv, 64] BF16
    int64_t stride_kb,
    int64_t stride_kh,
    int64_t stride_vb,
    int64_t stride_vh,
    const DeviceDecodeState* __restrict__ d_state,
    const int32_t* __restrict__ page_table,
    int max_pages_per_seq,
    int8_t* __restrict__ K_int8,          // [num_pages, H_kv, 64, 64]
    float* __restrict__ scale_K,          // [num_pages, H_kv, 64]
    half* __restrict__ V_fp16,            // [num_pages, H_kv, 64, 64]
    float* __restrict__ scale_V,          // [num_pages, H_kv]
    int32_t* __restrict__ shift_V,        // [num_pages, H_kv]
    const float* __restrict__ mean_K,     // [B, H_kv, 64]
    int H_kv) {

    __shared__ int smem_new_shift;
    __shared__ int smem_do_rescale;
    __shared__ float smem_rescale_factor;
    __shared__ float smem_inv_sv;

    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / H_kv;
    const int h_kv = bh % H_kv;
    const int slot = b + d_state->slot_offset;
    const int pos = d_state->pos[slot];
    if (pos < 0) return;

    const int logical_page = pos >> 6;
    const int in_page = pos & 63;
    if (logical_page >= max_pages_per_seq) return;
    const int phys_page = __ldg(page_table + static_cast<int64_t>(slot) * max_pages_per_seq + logical_page);
    if (phys_page < 0) return;

    const int tid = threadIdx.x;
    const int64_t ph_idx = static_cast<int64_t>(phys_page) * H_kv + h_kv;

    // Warp 0 lanes 0..7 quantize K_new [64] & inspect V_new [64] max_abs
    RawVec8U16 v_raw{};
    uint16_t v_max_bits = 0u;
    if (tid < 8) {
        const int col = tid * 8;
        const uint16_t* kp = K_new + static_cast<int64_t>(b) * stride_kb + static_cast<int64_t>(h_kv) * stride_kh + col;
        const uint16_t* vp = V_new + static_cast<int64_t>(b) * stride_vb + static_cast<int64_t>(h_kv) * stride_vh + col;
        RawVec8U16 k_raw = load_vec8_u16_aligned(kp);
        v_raw = load_vec8_u16_aligned(vp);
        v_max_bits = vec8_bf16_max_abs(v_raw);

        float kf[8];
        float k_amax = 0.0f;
        if constexpr (SMOOTH_K) {
            const float* mkp = mean_K + (static_cast<int64_t>(slot) * H_kv + h_kv) * 64 + col;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float val = bf16_bits_to_f32(k_raw.u[i]) - __ldg(mkp + i);
                kf[i] = val;
                k_amax = fmaxf(k_amax, fabsf(val));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float val = bf16_bits_to_f32(k_raw.u[i]);
                kf[i] = val;
                k_amax = fmaxf(k_amax, fabsf(val));
            }
        }
        k_amax = fmaxf(k_amax, __shfl_xor_sync(0x000000ffu, k_amax, 4));
        k_amax = fmaxf(k_amax, __shfl_xor_sync(0x000000ffu, k_amax, 2));
        k_amax = fmaxf(k_amax, __shfl_xor_sync(0x000000ffu, k_amax, 1));
        float inv_sk = compute_s8_inv_scale(k_amax);
        uint2 k_packed = pack_f32x8_to_s8x8(kf, k_amax, inv_sk);
        int8_t* k_dst = K_int8 + (ph_idx * 64 + in_page) * 64 + col;
        *reinterpret_cast<uint2*>(k_dst) = k_packed;
        if (tid == 0) {
            scale_K[ph_idx * 64 + in_page] = k_amax * (1.0f / 127.0f);
        }

        v_max_bits = max(v_max_bits, __shfl_xor_sync(0x000000ffu, v_max_bits, 4));
        v_max_bits = max(v_max_bits, __shfl_xor_sync(0x000000ffu, v_max_bits, 2));
        v_max_bits = max(v_max_bits, __shfl_xor_sync(0x000000ffu, v_max_bits, 1));

        if (tid == 0) {
            int cur_shift = (in_page == 0) ? UNINIT_SHIFT_SENTINEL : shift_V[ph_idx];
            int min_safe = compute_bf16_min_safe_shift(v_max_bits);
            int target_shift = cur_shift;
            int need_rescale = 0;
            float r_factor = 1.0f;

            if (cur_shift == UNINIT_SHIFT_SENTINEL) {
                if (min_safe != UNINIT_SHIFT_SENTINEL) {
                    target_shift = compute_bf16_headroom_shift(v_max_bits);
                }
            } else if (min_safe > cur_shift) {
                target_shift = compute_bf16_headroom_shift(v_max_bits);
                if (in_page > 0) {
                    need_rescale = 1;
                    r_factor = exp2_clamped(cur_shift - target_shift);
                }
            }

            if (target_shift != cur_shift || in_page == 0) {
                shift_V[ph_idx] = target_shift;
                scale_V[ph_idx] = (target_shift == UNINIT_SHIFT_SENTINEL) ? 1.0f : exp2_clamped(target_shift);
            }
            smem_new_shift = target_shift;
            smem_do_rescale = need_rescale;
            smem_rescale_factor = r_factor;
            smem_inv_sv = (target_shift == UNINIT_SHIFT_SENTINEL) ? 1.0f : exp2_clamped(-target_shift);
        }
    }
    __syncthreads();

    half* v_page = V_fp16 + ph_idx * (64 * 64);
    if (smem_do_rescale) {
        // Rescale ONLY the <= 63 prior tokens inside this single 64-token page!
        const float rf = smem_rescale_factor;
        const int r_step = tid >> 3;   // 0..7
        const int c_vec = (tid & 7) * 8;
        for (int r = r_step; r < in_page; r += 8) {
            uint4* vp = reinterpret_cast<uint4*>(v_page + r * 64 + c_vec);
            *vp = rescale_fp16vec8_f32(*vp, rf);
        }
    }

    if (tid < 8) {
        const int col = tid * 8;
        uint4 v_packed = convert_bf16vec8_to_fp16_scaled(v_raw, smem_inv_sv);
        *reinterpret_cast<uint4*>(v_page + in_page * 64 + col) = v_packed;
    }
}

// ===========================================================================
// 2. Page-64 SageKVCache Prefill / Chunk Populate Kernels (D = 64)
// ===========================================================================

static __global__ __launch_bounds__(256) void sage_mean_k_slot_partial_kernel(
    const uint16_t* __restrict__ K_new,   // [S_new, H_kv_stride] BF16
    float* __restrict__ partial_sum,      // [H_kv, splits, 64]
    int64_t stride_ks,
    int64_t stride_kh,
    int H_kv,
    int S_new,
    int splits,
    float final_scale) {

    __shared__ float smem_sum[32][64];
    const int h_kv = static_cast<int>(blockIdx.x);
    const int sp = static_cast<int>(blockIdx.y);
    const int rows_per = (S_new + splits - 1) / splits;
    const int s_start = sp * rows_per;
    const int s_end = min(S_new, s_start + rows_per);

    const int tid = threadIdx.x;
    const int r_off = tid >> 3;       // 0..31
    const int col = (tid & 7) * 8;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int s = s_start + r_off; s < s_end; s += 32) {
        RawVec8U16 raw = load_vec8_u16_aligned(
            K_new + static_cast<int64_t>(s) * stride_ks + static_cast<int64_t>(h_kv) * stride_kh + col);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += bf16_bits_to_f32(raw.u[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        smem_sum[r_off][col + i] = acc[i];
    }
    __syncthreads();

    if (tid < 64) {
        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            sum += smem_sum[r][tid];
        }
        partial_sum[(static_cast<int64_t>(h_kv) * splits + sp) * 64 + tid] = sum * final_scale;
    }
}

static __global__ __launch_bounds__(64) void sage_mean_k_slot_reduce_kernel(
    const float* __restrict__ partial_sum,
    float* __restrict__ mean_k_slot,
    int splits,
    float inv_s) {
    const int h_kv = static_cast<int>(blockIdx.x);
    const int d = threadIdx.x;
    float sum = 0.0f;
    for (int sp = 0; sp < splits; ++sp) {
        sum += partial_sum[(static_cast<int64_t>(h_kv) * splits + sp) * 64 + d];
    }
    mean_k_slot[static_cast<int64_t>(h_kv) * 64 + d] = sum * inv_s;
}

// Populates all touched pages for a single slot `slot_id` over `[start_pos, start_pos + S_new)`
// Grid: (num_touched_pages, H_kv), Block: 256 threads (32 rows/pass * 8 vecs)
template <bool SMOOTH_K>
__global__ __launch_bounds__(256) void sm75_paged_sage_kv_populate_pages_kernel(
    const uint16_t* __restrict__ K_new,   // [S_new, ... ] BF16
    const uint16_t* __restrict__ V_new,   // [S_new, ... ] BF16
    int64_t stride_ks,
    int64_t stride_kh,
    int64_t stride_vs,
    int64_t stride_vh,
    const int32_t* __restrict__ slot_page_table,
    int max_pages_per_seq,
    int8_t* __restrict__ K_int8,
    float* __restrict__ scale_K,
    half* __restrict__ V_fp16,
    float* __restrict__ scale_V,
    int32_t* __restrict__ shift_V,
    const float* __restrict__ slot_mean_K, // [H_kv, 64]
    int H_kv,
    int start_pos,
    int S_new,
    int first_logical_page) {

    __shared__ uint16_t smem_vmax[8];
    __shared__ int smem_do_rescale;
    __shared__ float smem_rf;
    __shared__ float smem_inv_sv;

    const int logical_page = first_logical_page + static_cast<int>(blockIdx.x);
    const int h_kv = static_cast<int>(blockIdx.y);
    if (logical_page >= max_pages_per_seq) return;
    const int phys_page = __ldg(slot_page_table + logical_page);
    if (phys_page < 0) return;

    const int page_pos0 = logical_page * 64;
    const int r_begin = max(0, start_pos - page_pos0);
    const int r_end = min(64, start_pos + S_new - page_pos0);
    if (r_begin >= r_end) return;

    const int tid = threadIdx.x;
    const int r_in_pass = tid >> 3;    // 0..31
    const int lane8 = tid & 7;         // 0..7
    const int col = lane8 * 8;
    const int64_t ph_idx = static_cast<int64_t>(phys_page) * H_kv + h_kv;

    float mk[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (SMOOTH_K) {
        const float* mkp = slot_mean_K + static_cast<int64_t>(h_kv) * 64 + col;
        #pragma unroll
        for (int i = 0; i < 8; ++i) mk[i] = __ldg(mkp + i);
    }

    uint16_t local_vmax = 0u;
    RawVec8U16 v_regs[2]{};

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = p * 32 + r_in_pass;
        const bool active_r = (r >= r_begin && r < r_end);
        float kf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float kamax = 0.0f;
        if (active_r) {
            const int s_idx = page_pos0 + r - start_pos;
            RawVec8U16 kr = load_vec8_u16_aligned(
                K_new + static_cast<int64_t>(s_idx) * stride_ks + static_cast<int64_t>(h_kv) * stride_kh + col);
            v_regs[p] = load_vec8_u16_aligned(
                V_new + static_cast<int64_t>(s_idx) * stride_vs + static_cast<int64_t>(h_kv) * stride_vh + col);
            local_vmax = max(local_vmax, vec8_bf16_max_abs(v_regs[p]));

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float val = bf16_bits_to_f32(kr.u[i]) - mk[i];
                kf[i] = val;
                kamax = fmaxf(kamax, fabsf(val));
            }
        }
        kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffffu, kamax, 4));
        kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffffu, kamax, 2));
        kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffffu, kamax, 1));
        if (active_r) {
            float inv_sk = compute_s8_inv_scale(kamax);
            uint2 kp = pack_f32x8_to_s8x8(kf, kamax, inv_sk);
            *reinterpret_cast<uint2*>(K_int8 + (ph_idx * 64 + r) * 64 + col) = kp;
            if (lane8 == 0) {
                scale_K[ph_idx * 64 + r] = kamax * (1.0f / 127.0f);
            }
        }
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        local_vmax = max(local_vmax, __shfl_xor_sync(0xffffffffu, local_vmax, mask));
    }
    if ((tid & 31) == 0) {
        smem_vmax[tid >> 5] = local_vmax;
    }
    __syncthreads();

    if (tid == 0) {
        uint16_t page_vmax = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) page_vmax = max(page_vmax, smem_vmax[w]);

        int cur_shift = (r_begin == 0) ? UNINIT_SHIFT_SENTINEL : shift_V[ph_idx];
        int min_safe = compute_bf16_min_safe_shift(page_vmax);
        int target_shift = cur_shift;
        int need_rescale = 0;
        float rf = 1.0f;

        if (cur_shift == UNINIT_SHIFT_SENTINEL) {
            if (min_safe != UNINIT_SHIFT_SENTINEL) {
                target_shift = compute_bf16_headroom_shift(page_vmax);
            }
        } else if (min_safe > cur_shift) {
            target_shift = compute_bf16_headroom_shift(page_vmax);
            if (r_begin > 0) {
                need_rescale = 1;
                rf = exp2_clamped(cur_shift - target_shift);
            }
        }
        shift_V[ph_idx] = target_shift;
        scale_V[ph_idx] = (target_shift == UNINIT_SHIFT_SENTINEL) ? 1.0f : exp2_clamped(target_shift);
        smem_do_rescale = need_rescale;
        smem_rf = rf;
        smem_inv_sv = (target_shift == UNINIT_SHIFT_SENTINEL) ? 1.0f : exp2_clamped(-target_shift);
    }
    __syncthreads();

    half* v_page = V_fp16 + ph_idx * (64 * 64);
    if (smem_do_rescale) {
        const float rf = smem_rf;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = p * 32 + r_in_pass;
            if (r < r_begin) {
                uint4* vp = reinterpret_cast<uint4*>(v_page + r * 64 + col);
                *vp = rescale_fp16vec8_f32(*vp, rf);
            }
        }
    }

    const float inv_sv = smem_inv_sv;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = p * 32 + r_in_pass;
        if (r >= r_begin && r < r_end) {
            *reinterpret_cast<uint4*>(v_page + r * 64 + col) = convert_bf16vec8_to_fp16_scaled(v_regs[p], inv_sv);
        }
    }
}

// ===========================================================================
// 3. Graph-Safe Sink-Invariant Paged Split-KV GQA Decode (D = 64, S_q = 1)
// ===========================================================================
// Grid: (B * H_kv * num_q_tiles, max_splits), Block: 128 threads
template <bool SMOOTH_K>
__global__ __launch_bounds__(128) void sm75_paged_sage_splitkv_decode_kernel(
    const uint16_t* __restrict__ Q,       // [B, H_q, 64] BF16
    int64_t stride_qb,
    int64_t stride_qh,
    const DeviceDecodeState* __restrict__ d_state,
    const int32_t* __restrict__ page_table,
    int max_pages_per_seq,
    const int8_t* __restrict__ K_int8,    // [num_pages, H_kv, 64, 64]
    const float* __restrict__ scale_K,    // [num_pages, H_kv, 64]
    const half* __restrict__ V_fp16,      // [num_pages, H_kv, 64, 64]
    const float* __restrict__ scale_V,    // [num_pages, H_kv]
    const float* __restrict__ mean_K,     // [B, H_kv, 64]
    const float* __restrict__ sinks_f32,  // [H_q] (optional)
    float* __restrict__ O_partial,        // [max_splits, B * H_q, 64]
    float* __restrict__ LSE_partial,      // [max_splits, B * H_q]
    float* __restrict__ Sink_LSE,         // [B * H_q]
    int B_active,
    int H_q,
    int H_kv,
    int gqa_ratio,
    int num_q_tiles,
    int max_splits,
    float sm_scale_log2e) {

    constexpr int D = 64;
    constexpr int Bc = 64;
    constexpr int BC_WARP = 16;
    constexpr int N_BC_WARP = 2;
    constexpr int THREADS = 128;
    constexpr int D_B16 = 32;
    constexpr int K_STEPS = 4;
    constexpr int D_TILES = 8;
    constexpr int D_GROUPS = 2;

    __shared__ alignas(16) half smem_buf[Bc * D];
    __shared__ float smem_sk[Bc];
    __shared__ float smem_sq[16];
    __shared__ float smem_ml[4][16][2];
    __shared__ float smem_row_m[16];
    __shared__ float smem_row_inv_l[16];

    uint16_t* const smem_s8_b16 = reinterpret_cast<uint16_t*>(smem_buf);

    const int linear_x = static_cast<int>(blockIdx.x);
    const int q_tile = linear_x % num_q_tiles;
    const int bh_kv = linear_x / num_q_tiles;
    const int b = bh_kv / H_kv;
    const int h_kv = bh_kv % H_kv;
    const int split_id = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;

    const int q_tile_start = q_tile * 16;
    const int total_q_rows = B_active * H_q;

    if (b >= B_active) {
        return;
    }

    const int slot = b + d_state->slot_offset;
    const int64_t slot_h_kv = static_cast<int64_t>(slot) * H_kv + h_kv;
    const int S_kv = d_state->seq_len[slot];
    const int total_kv_tiles = (S_kv > 0) ? ((S_kv + Bc - 1) / Bc) : 0;

    // Choose active split count dynamically on GPU (<= max_splits)
    const int base_ctas = B_active * H_kv * num_q_tiles;
    int target_splits = 1;
    if (total_kv_tiles > 1) {
        int raw = (216 + base_ctas - 1) / max(1, base_ctas);
        raw = min(max_splits, min(total_kv_tiles, max(1, raw)));
        int tiles_per = (total_kv_tiles + raw - 1) / raw;
        target_splits = (total_kv_tiles + tiles_per - 1) / tiles_per;
    }
    const int tiles_per_split = (total_kv_tiles > 0) ? ((total_kv_tiles + target_splits - 1) / target_splits) : 0;
    const int kt_start = split_id * tiles_per_split;
    const int kt_end = min(total_kv_tiles, kt_start + tiles_per_split);

    // Split 0 always computes Sink_LSE = sink[h_q] * LOG2E - sm_scale_log2e * dot(q_f32[h_q], mean_k[slot, h_kv])
    // even if S_kv == 0, AND quantizes Q inline when kt_start < kt_end.
    const int r_load = tid >> 3;   // 0..15
    const int lane8 = tid & 7;     // 0..7
    const int q_local = q_tile_start + r_load;
    const bool valid_q = (q_local < gqa_ratio);
    const int h_q_load = h_kv * gqa_ratio + q_local;

    if (kt_start >= kt_end) {
        if (split_id == 0 && Sink_LSE != nullptr) {
            float dot_mk = 0.0f;
            if (valid_q) {
                const int col = lane8 * 8;
                RawVec8U16 raw = load_vec8_u16_aligned(
                    Q + static_cast<int64_t>(b) * stride_qb + static_cast<int64_t>(h_q_load) * stride_qh + col);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float vf_i = bf16_bits_to_f32(raw.u[i]);
                    if constexpr (SMOOTH_K) {
                        dot_mk = fmaf(vf_i, __ldg(mean_K + slot_h_kv * 64 + col + i), dot_mk);
                    }
                }
            }
            if constexpr (SMOOTH_K) {
                dot_mk += __shfl_xor_sync(0xffffffffu, dot_mk, 4);
                dot_mk += __shfl_xor_sync(0xffffffffu, dot_mk, 2);
                dot_mk += __shfl_xor_sync(0xffffffffu, dot_mk, 1);
            }
            if (lane8 == 0 && valid_q) {
                float s_val = (sinks_f32 != nullptr) ? (__ldg(sinks_f32 + h_q_load) * LOG2E_F32) : -INFINITY;
                if (sinks_f32 != nullptr && SMOOTH_K) {
                    s_val -= sm_scale_log2e * dot_mk;
                }
                Sink_LSE[b * H_q + h_q_load] = s_val;
            }
        }
        if (tid < 16 && (q_tile_start + tid) < gqa_ratio) {
            const int h_q_i = h_kv * gqa_ratio + q_tile_start + tid;
            LSE_partial[static_cast<int64_t>(split_id) * total_q_rows + (b * H_q + h_q_i)] = -INFINITY;
        }
        return;
    }

    // 1. Inline Q INT8 quantization + exact sink_log2_eff on split 0
    {
        float vf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float amax = 0.0f;
        float dot_mk = 0.0f;
        const int col = lane8 * 8;
        if (valid_q) {
            RawVec8U16 raw = load_vec8_u16_aligned(
                Q + static_cast<int64_t>(b) * stride_qb + static_cast<int64_t>(h_q_load) * stride_qh + col);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float val = bf16_bits_to_f32(raw.u[i]);
                vf[i] = val;
                amax = fmaxf(amax, fabsf(val));
                if (split_id == 0 && Sink_LSE != nullptr && SMOOTH_K) {
                    dot_mk = fmaf(val, __ldg(mean_K + slot_h_kv * 64 + col + i), dot_mk);
                }
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        if (split_id == 0 && Sink_LSE != nullptr) {
            if constexpr (SMOOTH_K) {
                dot_mk += __shfl_xor_sync(0xffffffffu, dot_mk, 4);
                dot_mk += __shfl_xor_sync(0xffffffffu, dot_mk, 2);
                dot_mk += __shfl_xor_sync(0xffffffffu, dot_mk, 1);
            }
            if (lane8 == 0 && valid_q) {
                float s_val = (sinks_f32 != nullptr) ? (__ldg(sinks_f32 + h_q_load) * LOG2E_F32) : -INFINITY;
                if (sinks_f32 != nullptr && SMOOTH_K) {
                    s_val -= sm_scale_log2e * dot_mk;
                }
                Sink_LSE[b * H_q + h_q_load] = s_val;
            }
        }
        if (lane8 == 0) {
            smem_sq[r_load] = valid_q ? ((amax * (1.0f / 127.0f)) * sm_scale_log2e) : 0.0f;
        }
        const float inv_s = valid_q ? compute_s8_inv_scale(amax) : 0.0f;
        const float eff_amax = valid_q ? amax : 0.0f;
        uint2 packed = pack_f32x8_to_s8x8(vf, eff_amax, inv_s);
        *reinterpret_cast<uint2*>(smem_s8_b16 + swiz_b16_offset<D_B16>(r_load, lane8 * 4)) = packed;
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int sub_m = lane >> 3;
    const int sub_k = lane & 7;

    const int qr0 = group_id;
    const int qr1 = group_id + 8;
    uint32_t q_frag[K_STEPS][2];
    #pragma unroll
    for (int kd = 0; kd < K_STEPS; ++kd) {
        ldmatrix_x2(q_frag[kd], smem_s8_b16 + swiz_b16_offset<D_B16>(lane & 15, kd * 8));
    }
    const float sq0 = smem_sq[qr0];
    const float sq1 = smem_sq[qr1];
    __syncthreads();

    const int32_t* slot_pt = page_table + static_cast<int64_t>(slot) * max_pages_per_seq;
    const int s8_row_in_pass = tid >> 2;        // 0..31 (4 uint4s per 64B row)
    const int s8_vec_in_row = tid & 3;          // 0..3
    const int s8_col_bytes = s8_vec_in_row * 16;
    const int s8_col_b16 = s8_vec_in_row * 8;

    const int v_row_in_pass = tid >> 3;         // 0..15 (8 uint4s per 64*half row)
    const int v_col = (tid & 7) * 8;

    // Prime first K_int8 page tile
    {
        const int phys0 = __ldg(slot_pt + kt_start);
        const int64_t ph0 = static_cast<int64_t>(phys0) * H_kv + h_kv;
        const int8_t* kp0 = K_int8 + ph0 * (64 * 64);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = p * 32 + s8_row_in_pass;
            uint4 kv0 = __ldg(reinterpret_cast<const uint4*>(kp0 + r * 64 + s8_col_bytes));
            *reinterpret_cast<uint4*>(smem_s8_b16 + swiz_b16_offset<D_B16>(r, s8_col_b16)) = kv0;
        }
        if (tid < Bc) {
            const int gk = kt_start * Bc + tid;
            smem_sk[tid] = (gk < S_kv) ? __ldg(scale_K + ph0 * 64 + tid) : 0.0f;
        }
    }
    __syncthreads();

    float m_row0 = -INFINITY;
    float m_row1 = -INFINITY;
    float l_row0 = 0.0f;
    float l_row1 = 0.0f;

    float o_acc[D_TILES][4];
    #pragma unroll
    for (int nd = 0; nd < D_TILES; ++nd) {
        o_acc[nd][0] = 0.0f;
        o_acc[nd][1] = 0.0f;
        o_acc[nd][2] = 0.0f;
        o_acc[nd][3] = 0.0f;
    }

    const int warp_kv_off = warp_id * BC_WARP;

    for (int kt = kt_start; kt < kt_end; ++kt) {
        const int kv_start = kt * Bc;
        const int warp_kv_base = kv_start + warp_kv_off;
        const int phys_cur = __ldg(slot_pt + kt);
        const int64_t ph_cur = static_cast<int64_t>(phys_cur) * H_kv + h_kv;

        uint32_t p_frag[N_BC_WARP][2];
        {
            int32_t s_lo[N_BC_WARP][2];
            int32_t s_hi[N_BC_WARP][2];

            #pragma unroll
            for (int kd = 0; kd < K_STEPS; ++kd) {
                uint32_t k_frag[2];
                ldmatrix_x2(k_frag, smem_s8_b16 + swiz_b16_offset<D_B16>(warp_kv_off + (lane & 15), kd * 8));
                #pragma unroll
                for (int nb = 0; nb < N_BC_WARP; ++nb) {
                    if (kd == 0) {
                        const int32_t zero_i[2] = {0, 0};
                        mma_m8n8k16_s32(s_lo[nb], q_frag[0][0], k_frag[nb], zero_i);
                        mma_m8n8k16_s32(s_hi[nb], q_frag[0][1], k_frag[nb], zero_i);
                    } else {
                        mma_m8n8k16_s32(s_lo[nb], q_frag[kd][0], k_frag[nb], s_lo[nb]);
                        mma_m8n8k16_s32(s_hi[nb], q_frag[kd][1], k_frag[nb], s_hi[nb]);
                    }
                }
            }

            const bool check_bounds = (warp_kv_base + BC_WARP > S_kv);
            float s_f32[N_BC_WARP][4];
            #pragma unroll
            for (int nb = 0; nb < N_BC_WARP; ++nb) {
                const int c_in_tile = warp_kv_off + nb * 8 + tid_in_grp * 2;
                const float sk0 = smem_sk[c_in_tile];
                const float sk1 = smem_sk[c_in_tile + 1];
                s_f32[nb][0] = __int2float_rn(s_lo[nb][0]) * (sq0 * sk0);
                s_f32[nb][1] = __int2float_rn(s_lo[nb][1]) * (sq0 * sk1);
                s_f32[nb][2] = __int2float_rn(s_hi[nb][0]) * (sq1 * sk0);
                s_f32[nb][3] = __int2float_rn(s_hi[nb][1]) * (sq1 * sk1);

                if (check_bounds) {
                    const int gk0 = kv_start + c_in_tile;
                    if (gk0 >= S_kv) {
                        s_f32[nb][0] = -INFINITY;
                        s_f32[nb][2] = -INFINITY;
                    }
                    if (gk0 + 1 >= S_kv) {
                        s_f32[nb][1] = -INFINITY;
                        s_f32[nb][3] = -INFINITY;
                    }
                }
            }

            float m_blk0 = fmaxf(fmaxf(s_f32[0][0], s_f32[0][1]), fmaxf(s_f32[1][0], s_f32[1][1]));
            float m_blk1 = fmaxf(fmaxf(s_f32[0][2], s_f32[0][3]), fmaxf(s_f32[1][2], s_f32[1][3]));
            m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffffu, m_blk0, 1));
            m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffffu, m_blk0, 2));
            m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffffu, m_blk1, 1));
            m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffffu, m_blk1, 2));

            const float m_new0 = fmaxf(m_row0, m_blk0);
            const float m_new1 = fmaxf(m_row1, m_blk1);
            const float alpha0 = (m_row0 == -INFINITY) ? 0.0f : exp2f(m_row0 - m_new0);
            const float alpha1 = (m_row1 == -INFINITY) ? 0.0f : exp2f(m_row1 - m_new1);
            m_row0 = m_new0;
            m_row1 = m_new1;

            #pragma unroll
            for (int nd = 0; nd < D_TILES; ++nd) {
                o_acc[nd][0] *= alpha0;
                o_acc[nd][1] *= alpha0;
                o_acc[nd][2] *= alpha1;
                o_acc[nd][3] *= alpha1;
            }

            float l_blk0 = 0.0f;
            float l_blk1 = 0.0f;
            #pragma unroll
            for (int nb = 0; nb < N_BC_WARP; ++nb) {
                const float p0 = (s_f32[nb][0] == -INFINITY || m_new0 == -INFINITY) ? 0.0f : exp2f(s_f32[nb][0] - m_new0);
                const float p1 = (s_f32[nb][1] == -INFINITY || m_new0 == -INFINITY) ? 0.0f : exp2f(s_f32[nb][1] - m_new0);
                const float p2 = (s_f32[nb][2] == -INFINITY || m_new1 == -INFINITY) ? 0.0f : exp2f(s_f32[nb][2] - m_new1);
                const float p3 = (s_f32[nb][3] == -INFINITY || m_new1 == -INFINITY) ? 0.0f : exp2f(s_f32[nb][3] - m_new1);
                l_blk0 += (p0 + p1);
                l_blk1 += (p2 + p3);
                __half2 h0 = __floats2half2_rn(p0, p1);
                __half2 h1 = __floats2half2_rn(p2, p3);
                p_frag[nb][0] = *reinterpret_cast<uint32_t*>(&h0);
                p_frag[nb][1] = *reinterpret_cast<uint32_t*>(&h1);
            }
            l_blk0 += __shfl_xor_sync(0xffffffffu, l_blk0, 1);
            l_blk0 += __shfl_xor_sync(0xffffffffu, l_blk0, 2);
            l_blk1 += __shfl_xor_sync(0xffffffffu, l_blk1, 1);
            l_blk1 += __shfl_xor_sync(0xffffffffu, l_blk1, 2);
            l_row0 = fmaf(l_row0, alpha0, l_blk0);
            l_row1 = fmaf(l_row1, alpha1, l_blk1);
        }

        // Load V_fp16 [64, 64] for ph_cur into swizzled shared memory
        __syncthreads();
        {
            const half* vp_cur = V_fp16 + ph_cur * (64 * 64);
            const int valid_v_rows = min(Bc, S_kv - kv_start);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r = p * 16 + v_row_in_pass;
                uint4 v_u4 = (r < valid_v_rows)
                    ? __ldg(reinterpret_cast<const uint4*>(vp_cur + r * 64 + v_col))
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(smem_buf + swiz_hd_offset<D>(r, v_col)) = v_u4;
            }
        }
        __syncthreads();

        // Prefetch next K_int8 + scale_K behind HMMA.1688.F32
        uint4 next_k[2];
        float next_sk = 0.0f;
        if (kt + 1 < kt_end) {
            const int phys_next = __ldg(slot_pt + kt + 1);
            const int64_t ph_next = static_cast<int64_t>(phys_next) * H_kv + h_kv;
            const int8_t* kp_next = K_int8 + ph_next * (64 * 64);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r = p * 32 + s8_row_in_pass;
                next_k[p] = __ldg(reinterpret_cast<const uint4*>(kp_next + r * 64 + s8_col_bytes));
            }
            if (tid < Bc) {
                const int gk_next = (kt + 1) * Bc + tid;
                next_sk = (gk_next < S_kv) ? __ldg(scale_K + ph_next * 64 + tid) : 0.0f;
            }
        }

        // Per-page V scale applied cleanly per 64-token page!
        const float sv_page = __ldg(scale_V + ph_cur);
        #pragma unroll
        for (int dg = 0; dg < D_GROUPS; ++dg) {
            uint32_t v0_frag[4];
            uint32_t v1_frag[4];
            ldmatrix_x4_trans(v0_frag, smem_buf + swiz_hd_offset<D>(warp_kv_off + 0 * 8 + sub_k, dg * 32 + sub_m * 8));
            ldmatrix_x4_trans(v1_frag, smem_buf + swiz_hd_offset<D>(warp_kv_off + 1 * 8 + sub_k, dg * 32 + sub_m * 8));
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int nd = dg * 4 + ni;
                float pv_tmp[4];
                const float zero_c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_m16n8k8_f32(pv_tmp, p_frag[0][0], p_frag[0][1], v0_frag[ni], zero_c);
                mma_m16n8k8_f32(pv_tmp, p_frag[1][0], p_frag[1][1], v1_frag[ni], pv_tmp);
                o_acc[nd][0] = fmaf(pv_tmp[0], sv_page, o_acc[nd][0]);
                o_acc[nd][1] = fmaf(pv_tmp[1], sv_page, o_acc[nd][1]);
                o_acc[nd][2] = fmaf(pv_tmp[2], sv_page, o_acc[nd][2]);
                o_acc[nd][3] = fmaf(pv_tmp[3], sv_page, o_acc[nd][3]);
            }
        }

        if (kt + 1 < kt_end) {
            __syncthreads();
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r = p * 32 + s8_row_in_pass;
                *reinterpret_cast<uint4*>(smem_s8_b16 + swiz_b16_offset<D_B16>(r, s8_col_b16)) = next_k[p];
            }
            if (tid < Bc) {
                smem_sk[tid] = next_sk;
            }
            __syncthreads();
        }
    }

    if (tid_in_grp == 0) {
        smem_ml[warp_id][qr0][0] = m_row0;
        smem_ml[warp_id][qr0][1] = l_row0;
        smem_ml[warp_id][qr1][0] = m_row1;
        smem_ml[warp_id][qr1][1] = l_row1;
    }
    __syncthreads();

    if (tid < 16) {
        const int r = tid;
        float m_c = fmaxf(
            fmaxf(smem_ml[0][r][0], smem_ml[1][r][0]),
            fmaxf(smem_ml[2][r][0], smem_ml[3][r][0]));
        float l_c = 0.0f;
        if (m_c != -INFINITY) {
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float mw = smem_ml[w][r][0];
                if (mw != -INFINITY) {
                    l_c = fmaf(smem_ml[w][r][1], exp2f(mw - m_c), l_c);
                }
            }
        }
        smem_row_m[r] = m_c;
        smem_row_inv_l[r] = (l_c > 0.0f) ? (1.0f / l_c) : 0.0f;

        const int q_loc = q_tile_start + r;
        if (q_loc < gqa_ratio) {
            const int h_q_r = h_kv * gqa_ratio + q_loc;
            const int64_t lse_idx = static_cast<int64_t>(split_id) * total_q_rows + (b * H_q + h_q_r);
            LSE_partial[lse_idx] = (l_c > 0.0f && m_c != -INFINITY) ? (m_c + log2f(l_c)) : -INFINITY;
        }
    }
    __syncthreads();

    const float m_c0 = smem_row_m[qr0];
    const float m_c1 = smem_row_m[qr1];
    const float w0 = (m_row0 != -INFINITY && m_c0 != -INFINITY) ? (exp2f(m_row0 - m_c0) * smem_row_inv_l[qr0]) : 0.0f;
    const float w1 = (m_row1 != -INFINITY && m_c1 != -INFINITY) ? (exp2f(m_row1 - m_c1) * smem_row_inv_l[qr1]) : 0.0f;

    float* const smem_red = reinterpret_cast<float*>(smem_buf);
    constexpr int HALF_D = 32;
    constexpr int HALF_TILES = 4;
    constexpr int PAIRS_PER_HALF = 16;
    constexpr int TOTAL_HALF_PAIRS = 256;

    #pragma unroll
    for (int hd = 0; hd < 2; ++hd) {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < HALF_TILES; ++i) {
            const int nd = hd * HALF_TILES + i;
            const int c_local = i * 8 + tid_in_grp * 2;
            *reinterpret_cast<float2*>(smem_red + (warp_id * 16 + qr0) * HALF_D + c_local) =
                make_float2(o_acc[nd][0] * w0, o_acc[nd][1] * w0);
            *reinterpret_cast<float2*>(smem_red + (warp_id * 16 + qr1) * HALF_D + c_local) =
                make_float2(o_acc[nd][2] * w1, o_acc[nd][3] * w1);
        }
        __syncthreads();

        #pragma unroll
        for (int idx = tid; idx < TOTAL_HALF_PAIRS; idx += THREADS) {
            const int r = idx / PAIRS_PER_HALF;
            const int c_local = (idx % PAIRS_PER_HALF) * 2;
            const int q_loc = q_tile_start + r;
            if (q_loc < gqa_ratio) {
                const float2 s0 = *reinterpret_cast<const float2*>(smem_red + (0 * 16 + r) * HALF_D + c_local);
                const float2 s1 = *reinterpret_cast<const float2*>(smem_red + (1 * 16 + r) * HALF_D + c_local);
                const float2 s2 = *reinterpret_cast<const float2*>(smem_red + (2 * 16 + r) * HALF_D + c_local);
                const float2 s3 = *reinterpret_cast<const float2*>(smem_red + (3 * 16 + r) * HALF_D + c_local);
                const float v0 = (s0.x + s1.x) + (s2.x + s3.x);
                const float v1 = (s0.y + s1.y) + (s2.y + s3.y);
                const int h_q_r = h_kv * gqa_ratio + q_loc;
                const int64_t off = (static_cast<int64_t>(split_id) * total_q_rows + (b * H_q + h_q_r)) * D + hd * HALF_D + c_local;
                *reinterpret_cast<float2*>(O_partial + off) = make_float2(v0, v1);
            }
        }
    }
}

// 1-warp (32 threads for D = 64) exact LSE + Sink combine kernel
static __global__ __launch_bounds__(32) void sm75_paged_sage_splitkv_combine_kernel(
    const float* __restrict__ O_partial,
    const float* __restrict__ LSE_partial,
    const float* __restrict__ Sink_LSE,
    void* __restrict__ O,
    RawDtype out_t,
    int total_q_rows,
    int max_splits) {

    constexpr int D = 64;
    __shared__ float smem_w[32];
    __shared__ float smem_inv_sum;

    const int row_idx = static_cast<int>(blockIdx.x);
    if (row_idx >= total_q_rows) return;
    const int tid = threadIdx.x;
    const int col0 = tid * 2;

    float lse = (tid < max_splits)
        ? __ldg(LSE_partial + static_cast<int64_t>(tid) * total_q_rows + row_idx)
        : -INFINITY;
    float sink_lse = (Sink_LSE != nullptr) ? __ldg(Sink_LSE + row_idx) : -INFINITY;

    float lse_max = fmaxf(lse, sink_lse);
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        lse_max = fmaxf(lse_max, __shfl_xor_sync(0xffffffffu, lse_max, mask));
    }
    float w = (lse != -INFINITY && lse_max != -INFINITY) ? exp2f(lse - lse_max) : 0.0f;
    smem_w[tid] = w;
    float w_sum = w;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        w_sum += __shfl_xor_sync(0xffffffffu, w_sum, mask);
    }
    if (tid == 0) {
        float w_sink = (sink_lse != -INFINITY && lse_max != -INFINITY) ? exp2f(sink_lse - lse_max) : 0.0f;
        float denom = w_sum + w_sink;
        smem_inv_sum = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncwarp();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const float inv_sum = smem_inv_sum;
    if (inv_sum > 0.0f) {
        for (int s = 0; s < max_splits; ++s) {
            const float ws = smem_w[s];
            if (ws > 0.0f) {
                const float2 ov = __ldg(reinterpret_cast<const float2*>(
                    O_partial + (static_cast<int64_t>(s) * total_q_rows + row_idx) * D + col0));
                acc0 = fmaf(ov.x, ws, acc0);
                acc1 = fmaf(ov.y, ws, acc1);
            }
        }
        acc0 *= inv_sum;
        acc1 *= inv_sum;
    }
    store_typed_pair_f32(O, out_t, static_cast<size_t>(row_idx) * D + col0, acc0, acc1);
}

// ===========================================================================
// 4. Lossless SWA=128 BF16 Ring-Buffer Decode & Banded O(S * 128) Prefill
// ===========================================================================

// Appends K_new [B, H_kv, 64] & V_new [B, H_kv, 64] to SWA=128 ring [B_max, H_kv, 128, 64]
static __global__ __launch_bounds__(64) void sm75_swa128_append_decode_kernel(
    const uint16_t* __restrict__ K_new,
    const uint16_t* __restrict__ V_new,
    int64_t stride_kb,
    int64_t stride_kh,
    int64_t stride_vb,
    int64_t stride_vh,
    const DeviceDecodeState* __restrict__ d_state,
    uint16_t* __restrict__ K_ring,   // [B_max, H_kv, 128, 64]
    uint16_t* __restrict__ V_ring,   // [B_max, H_kv, 128, 64]
    int H_kv) {

    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / H_kv;
    const int slot = b + d_state->slot_offset;
    const int h_kv = bh % H_kv;
    const int pos = d_state->pos[slot];
    if (pos < 0) return;
    const int slot128 = pos & 127;
    const int tid = threadIdx.x;
    if (tid < 8) {
        const int col = tid * 8;
        const int64_t dst_off = ((static_cast<int64_t>(slot) * H_kv + h_kv) * 128 + slot128) * 64 + col;
        *reinterpret_cast<uint4*>(K_ring + dst_off) = __ldg(reinterpret_cast<const uint4*>(
            K_new + static_cast<int64_t>(b) * stride_kb + static_cast<int64_t>(h_kv) * stride_kh + col));
        *reinterpret_cast<uint4*>(V_ring + dst_off) = __ldg(reinterpret_cast<const uint4*>(
            V_new + static_cast<int64_t>(b) * stride_vb + static_cast<int64_t>(h_kv) * stride_vh + col));
    }
}

// Lossless BF16->FP32 SWA=128 Decode Kernel (1 CTA per (b, h_q), 128 threads = 4 warps * 32 keys/warp)
static __global__ __launch_bounds__(128) void sm75_swa128_decode_kernel(
    const uint16_t* __restrict__ Q,       // [B, H_q, 64] BF16
    int64_t stride_qb,
    int64_t stride_qh,
    const DeviceDecodeState* __restrict__ d_state,
    const uint16_t* __restrict__ K_ring,  // [B_max, H_kv, 128, 64] BF16
    const uint16_t* __restrict__ V_ring,  // [B_max, H_kv, 128, 64] BF16
    const float* __restrict__ sinks_f32,  // [H_q]
    void* __restrict__ O,                 // [B, H_q, 64]
    RawDtype out_t,
    int H_q,
    int H_kv,
    int gqa_ratio,
    float sm_scale) {

    __shared__ float smem_q[64];
    __shared__ float smem_scores[128];
    __shared__ float smem_warp_m[4];
    __shared__ float smem_warp_l[4];
    __shared__ float smem_max;
    __shared__ float smem_inv_sum;
    __shared__ float smem_o[4][64];

    const int bh_q = static_cast<int>(blockIdx.x);
    const int b = bh_q / H_q;
    const int slot = b + d_state->slot_offset;
    const int h_q = bh_q % H_q;
    const int h_kv = h_q / gqa_ratio;
    const int pos = d_state->pos[slot];
    const int n_valid = (pos >= 0) ? min(pos + 1, 128) : 0;

    const int tid = threadIdx.x;
    if (tid < 64) {
        uint16_t q_raw = __ldg(Q + static_cast<int64_t>(b) * stride_qb + static_cast<int64_t>(h_q) * stride_qh + tid);
        smem_q[tid] = bf16_bits_to_f32(q_raw) * sm_scale;
    }
    __syncthreads();

    // 128 threads: each thread computes 1 exact FP32 dot product for key index `k_idx = tid` (0..127)!
    const int64_t kv_base = (static_cast<int64_t>(slot) * H_kv + h_kv) * (128 * 64);
    float score = -INFINITY;
    if (tid < n_valid) {
        const uint16_t* kp = K_ring + kv_base + tid * 64;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < 64; c += 8) {
            RawVec8U16 kr = load_vec8_u16_aligned(kp + c);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot = fmaf(smem_q[c + i], bf16_bits_to_f32(kr.u[i]), dot);
            }
        }
        score = dot;
    }

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    float w_max = score;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        w_max = fmaxf(w_max, __shfl_xor_sync(0xffffffffu, w_max, mask));
    }
    if (lane == 0) smem_warp_m[warp_id] = w_max;
    __syncthreads();

    if (tid == 0) {
        float g_max = fmaxf(fmaxf(smem_warp_m[0], smem_warp_m[1]), fmaxf(smem_warp_m[2], smem_warp_m[3]));
        if (sinks_f32 != nullptr) {
            g_max = fmaxf(g_max, __ldg(sinks_f32 + h_q));
        }
        smem_max = g_max;
    }
    __syncthreads();

    const float g_max = smem_max;
    float p = (score != -INFINITY && g_max != -INFINITY) ? expf(score - g_max) : 0.0f;
    smem_scores[tid] = p;

    float w_sum = p;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        w_sum += __shfl_xor_sync(0xffffffffu, w_sum, mask);
    }
    if (lane == 0) smem_warp_l[warp_id] = w_sum;
    __syncthreads();

    if (tid == 0) {
        float denom = (smem_warp_l[0] + smem_warp_l[1]) + (smem_warp_l[2] + smem_warp_l[3]);
        if (sinks_f32 != nullptr && g_max != -INFINITY) {
            denom += expf(__ldg(sinks_f32 + h_q) - g_max);
        }
        smem_inv_sum = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();

    // Weighted V reduction: 4 warps split 128 keys into 32 keys/warp; within each warp, 32 lanes cover d = 0..63 (2 dims/lane)
    const int d0 = lane * 2;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int k_start = warp_id * 32;
    const int k_end = min(n_valid, k_start + 32);
    for (int k = k_start; k < k_end; ++k) {
        float pk = smem_scores[k];
        uint32_t v_pair = __ldg(reinterpret_cast<const uint32_t*>(V_ring + kv_base + k * 64 + d0));
        acc0 = fmaf(pk, bf16_bits_to_f32(static_cast<uint16_t>(v_pair & 0xFFFFu)), acc0);
        acc1 = fmaf(pk, bf16_bits_to_f32(static_cast<uint16_t>(v_pair >> 16)), acc1);
    }
    smem_o[warp_id][d0] = acc0;
    smem_o[warp_id][d0 + 1] = acc1;
    __syncthreads();

    if (warp_id == 0) {
        const float inv_s = smem_inv_sum;
        float out0 = ((smem_o[0][d0] + smem_o[1][d0]) + (smem_o[2][d0] + smem_o[3][d0])) * inv_s;
        float out1 = ((smem_o[0][d0 + 1] + smem_o[1][d0 + 1]) + (smem_o[2][d0 + 1] + smem_o[3][d0 + 1])) * inv_s;
        store_typed_pair_f32(O, out_t, static_cast<size_t>(bh_q) * 64 + d0, out0, out1);
    }
}

// Banded O(S_new * 128) Lossless SWA=128 Prefill Kernel (supports start_pos >= 0 via prior K_ring/V_ring!)
// Grid: (S_new, H_q), Block: 128 threads
static __global__ __launch_bounds__(128) void sm75_swa128_prefill_kernel(
    const uint16_t* __restrict__ Q_new,   // [S_new, H_q, 64] BF16
    int64_t stride_qs,
    int64_t stride_qh,
    const uint16_t* __restrict__ K_new,   // [S_new, H_kv, 64] BF16
    int64_t stride_ks,
    int64_t stride_kh,
    const uint16_t* __restrict__ V_new,   // [S_new, H_kv, 64] BF16
    int64_t stride_vs,
    int64_t stride_vh,
    const uint16_t* __restrict__ K_ring_slot, // [H_kv, 128, 64] BF16 (prior window when start_pos > 0)
    const uint16_t* __restrict__ V_ring_slot, // [H_kv, 128, 64] BF16
    const float* __restrict__ sinks_f32,  // [H_q]
    void* __restrict__ O,                 // [S_new, H_q, 64]
    RawDtype out_t,
    int S_new,
    int H_q,
    int H_kv,
    int gqa_ratio,
    int start_pos,
    float sm_scale) {

    __shared__ float smem_q[64];
    __shared__ float smem_scores[128];
    __shared__ float smem_warp_m[4];
    __shared__ float smem_warp_l[4];
    __shared__ float smem_max;
    __shared__ float smem_inv_sum;
    __shared__ float smem_o[4][64];

    const int qs = static_cast<int>(blockIdx.x);
    const int h_q = static_cast<int>(blockIdx.y);
    if (qs >= S_new) return;
    const int h_kv = h_q / gqa_ratio;
    const int g_q = start_pos + qs;
    const int g_k_min = max(0, g_q - 127);
    const int n_win = g_q - g_k_min + 1;  // 1..128

    const int tid = threadIdx.x;
    if (tid < 64) {
        uint16_t q_raw = __ldg(Q_new + static_cast<int64_t>(qs) * stride_qs + static_cast<int64_t>(h_q) * stride_qh + tid);
        smem_q[tid] = bf16_bits_to_f32(q_raw) * sm_scale;
    }
    __syncthreads();

    float score = -INFINITY;
    if (tid < n_win) {
        const int g_k = g_k_min + tid;
        const uint16_t* kp = (g_k >= start_pos)
            ? (K_new + static_cast<int64_t>(g_k - start_pos) * stride_ks + static_cast<int64_t>(h_kv) * stride_kh)
            : (K_ring_slot + (static_cast<int64_t>(h_kv) * 128 + (g_k & 127)) * 64);
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < 64; c += 8) {
            RawVec8U16 kr = load_vec8_u16_aligned(kp + c);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot = fmaf(smem_q[c + i], bf16_bits_to_f32(kr.u[i]), dot);
            }
        }
        score = dot;
    }

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    float w_max = score;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        w_max = fmaxf(w_max, __shfl_xor_sync(0xffffffffu, w_max, mask));
    }
    if (lane == 0) smem_warp_m[warp_id] = w_max;
    __syncthreads();

    if (tid == 0) {
        float g_max = fmaxf(fmaxf(smem_warp_m[0], smem_warp_m[1]), fmaxf(smem_warp_m[2], smem_warp_m[3]));
        if (sinks_f32 != nullptr) {
            g_max = fmaxf(g_max, __ldg(sinks_f32 + h_q));
        }
        smem_max = g_max;
    }
    __syncthreads();

    const float g_max = smem_max;
    float p = (score != -INFINITY && g_max != -INFINITY) ? expf(score - g_max) : 0.0f;
    smem_scores[tid] = p;

    float w_sum = p;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        w_sum += __shfl_xor_sync(0xffffffffu, w_sum, mask);
    }
    if (lane == 0) smem_warp_l[warp_id] = w_sum;
    __syncthreads();

    if (tid == 0) {
        float denom = (smem_warp_l[0] + smem_warp_l[1]) + (smem_warp_l[2] + smem_warp_l[3]);
        if (sinks_f32 != nullptr && g_max != -INFINITY) {
            denom += expf(__ldg(sinks_f32 + h_q) - g_max);
        }
        smem_inv_sum = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();

    const int d0 = lane * 2;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int w_start = warp_id * 32;
    const int w_end = min(n_win, w_start + 32);
    for (int wi = w_start; wi < w_end; ++wi) {
        const int g_k = g_k_min + wi;
        const uint16_t* vp = (g_k >= start_pos)
            ? (V_new + static_cast<int64_t>(g_k - start_pos) * stride_vs + static_cast<int64_t>(h_kv) * stride_vh)
            : (V_ring_slot + (static_cast<int64_t>(h_kv) * 128 + (g_k & 127)) * 64);
        float pk = smem_scores[wi];
        uint32_t v_pair = __ldg(reinterpret_cast<const uint32_t*>(vp + d0));
        acc0 = fmaf(pk, bf16_bits_to_f32(static_cast<uint16_t>(v_pair & 0xFFFFu)), acc0);
        acc1 = fmaf(pk, bf16_bits_to_f32(static_cast<uint16_t>(v_pair >> 16)), acc1);
    }
    smem_o[warp_id][d0] = acc0;
    smem_o[warp_id][d0 + 1] = acc1;
    __syncthreads();

    if (warp_id == 0) {
        const float inv_s = smem_inv_sum;
        float out0 = ((smem_o[0][d0] + smem_o[1][d0]) + (smem_o[2][d0] + smem_o[3][d0])) * inv_s;
        float out1 = ((smem_o[0][d0 + 1] + smem_o[1][d0 + 1]) + (smem_o[2][d0 + 1] + smem_o[3][d0 + 1])) * inv_s;
        store_typed_pair_f32(O, out_t, (static_cast<size_t>(qs) * H_q + h_q) * 64 + d0, out0, out1);
    }
}

// Updates SWA=128 ring buffer with the tail min(S_new, 128) tokens after SWA prefill
static __global__ __launch_bounds__(128) void sm75_swa128_commit_tail_kernel(
    const uint16_t* __restrict__ K_new,
    int64_t stride_ks,
    int64_t stride_kh,
    const uint16_t* __restrict__ V_new,
    int64_t stride_vs,
    int64_t stride_vh,
    uint16_t* __restrict__ K_ring_slot,
    uint16_t* __restrict__ V_ring_slot,
    int S_new,
    int H_kv,
    int start_pos) {

    const int tail_len = min(S_new, 128);
    const int s_first = S_new - tail_len;
    const int idx = static_cast<int>(blockIdx.x); // 0 .. tail_len * H_kv - 1
    if (idx >= tail_len * H_kv) return;
    const int t_off = idx / H_kv;
    const int h_kv = idx % H_kv;
    const int s_idx = s_first + t_off;
    const int slot128 = (start_pos + s_idx) & 127;

    const int tid = threadIdx.x;
    if (tid < 8) {
        const int col = tid * 8;
        const int64_t dst_off = (static_cast<int64_t>(h_kv) * 128 + slot128) * 64 + col;
        *reinterpret_cast<uint4*>(K_ring_slot + dst_off) = __ldg(reinterpret_cast<const uint4*>(
            K_new + static_cast<int64_t>(s_idx) * stride_ks + static_cast<int64_t>(h_kv) * stride_kh + col));
        *reinterpret_cast<uint4*>(V_ring_slot + dst_off) = __ldg(reinterpret_cast<const uint4*>(
            V_new + static_cast<int64_t>(s_idx) * stride_vs + static_cast<int64_t>(h_kv) * stride_vh + col));
    }
}

// ===========================================================================
// 5. Prefill Full-Attention: SageAttention-2 (pv_quant="int8", smooth_k, smooth_v + sinks)
//    & Exact Multi-Query Paged Attention for S < 64 / Continuation Chunks
// ===========================================================================

static __global__ __launch_bounds__(128) void sage_prefill_quant_q_sinks_kernel(
    const uint16_t* __restrict__ Q,       // [S_q, H_q, 64] BF16
    int64_t stride_qs,
    int64_t stride_qh,
    const float* __restrict__ mean_K,     // [H_kv, 64]
    const float* __restrict__ sinks_f32,  // [H_q]
    int8_t* __restrict__ Q_int8,          // [H_q, S_q_pad64, 64]
    float* __restrict__ scale_Q,          // [H_q, num_q16_blocks]
    float* __restrict__ Sink_LSE,         // [H_q, S_q_pad64]
    int H_q,
    int gqa_ratio,
    int S_q,
    int S_q_pad64,
    int num_q16_blocks,
    float sm_scale_log2e) {

    __shared__ float smem_warp_max[4];
    __shared__ float smem_amax;

    const int blk_idx = static_cast<int>(blockIdx.x);
    const int q16_blk = blk_idx % num_q16_blocks;
    const int h_q = blk_idx / num_q16_blocks;
    const int h_kv = h_q / gqa_ratio;

    const int tid = threadIdx.x;
    const int r_in_blk = tid >> 3;  // 0..15
    const int lane8 = tid & 7;      // 0..7
    const int col = lane8 * 8;
    const int g_s = q16_blk * 16 + r_in_blk;

    float vf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float local_max = 0.0f;
    float dot_mk = 0.0f;

    if (g_s < S_q) {
        RawVec8U16 raw = load_vec8_u16_aligned(
            Q + static_cast<int64_t>(g_s) * stride_qs + static_cast<int64_t>(h_q) * stride_qh + col);
        const float* mkp = mean_K + static_cast<int64_t>(h_kv) * 64 + col;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float val = bf16_bits_to_f32(raw.u[i]);
            vf[i] = val;
            local_max = fmaxf(local_max, fabsf(val));
            if (mean_K != nullptr && sinks_f32 != nullptr) {
                dot_mk = fmaf(val, __ldg(mkp + i), dot_mk);
            }
        }
    }

    if (Sink_LSE != nullptr) {
        if (mean_K != nullptr && sinks_f32 != nullptr) {
            dot_mk += __shfl_xor_sync(0xffffffffu, dot_mk, 4);
            dot_mk += __shfl_xor_sync(0xffffffffu, dot_mk, 2);
            dot_mk += __shfl_xor_sync(0xffffffffu, dot_mk, 1);
        }
        if (lane8 == 0 && g_s < S_q_pad64) {
            float s_val = (sinks_f32 != nullptr && g_s < S_q)
                ? (__ldg(sinks_f32 + h_q) * LOG2E_F32 - ((mean_K != nullptr) ? (sm_scale_log2e * dot_mk) : 0.0f))
                : -INFINITY;
            Sink_LSE[static_cast<int64_t>(h_q) * S_q_pad64 + g_s] = s_val;
        }
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, mask));
    }
    if ((tid & 31) == 0) {
        smem_warp_max[tid >> 5] = local_max;
    }
    __syncthreads();

    if (tid == 0) {
        float m = fmaxf(fmaxf(smem_warp_max[0], smem_warp_max[1]), fmaxf(smem_warp_max[2], smem_warp_max[3]));
        smem_amax = m;
        scale_Q[blk_idx] = m * (1.0f / 127.0f);
    }
    __syncthreads();

    const float amax = smem_amax;
    const float inv_s = (g_s < S_q) ? compute_s8_inv_scale(amax) : 0.0f;
    const float eff_amax = (g_s < S_q) ? amax : 0.0f;
    uint2 packed = pack_f32x8_to_s8x8(vf, eff_amax, inv_s);
    *reinterpret_cast<uint2*>(Q_int8 + (static_cast<int64_t>(h_q) * S_q_pad64 + g_s) * 64 + col) = packed;
}

static __global__ __launch_bounds__(256) void sage_prefill_quant_k_tile64_kernel(
    const uint16_t* __restrict__ K,       // [S_kv, H_kv, 64] BF16
    int64_t stride_ks,
    int64_t stride_kh,
    const float* __restrict__ mean_K,     // [H_kv, 64]
    int8_t* __restrict__ K_int8,          // [H_kv, S_kv_pad64, 64]
    float* __restrict__ scale_K_tile,     // [H_kv, num_k64_blocks]
    int S_kv,
    int S_kv_pad64,
    int num_k64_blocks) {

    __shared__ float smem_warp_max[8];
    __shared__ float smem_amax;

    const int blk_idx = static_cast<int>(blockIdx.x);
    const int k64_blk = blk_idx % num_k64_blocks;
    const int h_kv = blk_idx / num_k64_blocks;

    const int tid = threadIdx.x;
    const int r_in_pass = tid >> 3;   // 0..31
    const int col = (tid & 7) * 8;
    const int kv_start = k64_blk * 64;

    float mk[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (mean_K != nullptr) {
        const float* mkp = mean_K + static_cast<int64_t>(h_kv) * 64 + col;
        #pragma unroll
        for (int i = 0; i < 8; ++i) mk[i] = __ldg(mkp + i);
    }

    float vf[2][8];
    float local_max = 0.0f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int g_s = kv_start + p * 32 + r_in_pass;
        if (g_s < S_kv) {
            RawVec8U16 raw = load_vec8_u16_aligned(
                K + static_cast<int64_t>(g_s) * stride_ks + static_cast<int64_t>(h_kv) * stride_kh + col);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float val = bf16_bits_to_f32(raw.u[i]) - mk[i];
                vf[p][i] = val;
                local_max = fmaxf(local_max, fabsf(val));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) vf[p][i] = 0.0f;
        }
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, mask));
    }
    if ((tid & 31) == 0) smem_warp_max[tid >> 5] = local_max;
    __syncthreads();

    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, smem_warp_max[w]);
        smem_amax = m;
        scale_K_tile[blk_idx] = m * (1.0f / 127.0f);
    }
    __syncthreads();

    const float amax = smem_amax;
    const float inv_s = compute_s8_inv_scale(amax);
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int g_s = kv_start + p * 32 + r_in_pass;
        const float eff = (g_s < S_kv) ? amax : 0.0f;
        uint2 packed = pack_f32x8_to_s8x8(vf[p], eff, (g_s < S_kv) ? inv_s : 0.0f);
        *reinterpret_cast<uint2*>(K_int8 + (static_cast<int64_t>(h_kv) * S_kv_pad64 + g_s) * 64 + col) = packed;
    }
}

static __global__ __launch_bounds__(256) void sage_prefill_v_stats_partial_kernel(
    const uint16_t* __restrict__ V,
    int64_t stride_vs,
    int64_t stride_vh,
    float* __restrict__ partial_stats,    // [H_kv, splits, 3, 64] (sum, min, max)
    int S_kv,
    int splits,
    int rows_per_split) {

    __shared__ float smem_sum[32][64];
    __shared__ float smem_min[32][64];
    __shared__ float smem_max[32][64];

    const int h_kv = static_cast<int>(blockIdx.x);
    const int sp = static_cast<int>(blockIdx.y);
    const int s_start = sp * rows_per_split;
    const int s_end = min(S_kv, s_start + rows_per_split);

    const int tid = threadIdx.x;
    const int r_off = tid >> 3;
    const int col = (tid & 7) * 8;

    float sum8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float min8[8], max8[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        min8[i] = INFINITY;
        max8[i] = -INFINITY;
    }

    for (int s = s_start + r_off; s < s_end; s += 32) {
        RawVec8U16 raw = load_vec8_u16_aligned(
            V + static_cast<int64_t>(s) * stride_vs + static_cast<int64_t>(h_kv) * stride_vh + col);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float val = bf16_bits_to_f32(raw.u[i]);
            sum8[i] += val;
            min8[i] = fminf(min8[i], val);
            max8[i] = fmaxf(max8[i], val);
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        smem_sum[r_off][col + i] = sum8[i];
        smem_min[r_off][col + i] = min8[i];
        smem_max[r_off][col + i] = max8[i];
    }
    __syncthreads();

    if (tid < 64) {
        float s = 0.0f, mn = INFINITY, mx = -INFINITY;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s += smem_sum[r][tid];
            mn = fminf(mn, smem_min[r][tid]);
            mx = fmaxf(mx, smem_max[r][tid]);
        }
        float* base = partial_stats + ((static_cast<int64_t>(h_kv) * splits + sp) * 3) * 64;
        base[0 * 64 + tid] = s;
        base[1 * 64 + tid] = mn;
        base[2 * 64 + tid] = mx;
    }
}

static __global__ __launch_bounds__(64) void sage_prefill_v_stats_reduce_kernel(
    const float* __restrict__ partial_stats,
    float* __restrict__ mean_V,
    float* __restrict__ scale_V_chan,
    int splits,
    int S_kv) {

    const int h_kv = static_cast<int>(blockIdx.x);
    const int d = threadIdx.x;
    float s = 0.0f, mn = INFINITY, mx = -INFINITY;
    for (int sp = 0; sp < splits; ++sp) {
        const float* base = partial_stats + ((static_cast<int64_t>(h_kv) * splits + sp) * 3) * 64;
        s += base[0 * 64 + d];
        mn = fminf(mn, base[1 * 64 + d]);
        mx = fmaxf(mx, base[2 * 64 + d]);
    }
    const float mv = (S_kv > 0) ? (s / static_cast<float>(S_kv)) : 0.0f;
    mean_V[static_cast<int64_t>(h_kv) * 64 + d] = mv;
    const float amax = fmaxf(fabsf(mn - mv), fabsf(mx - mv));
    scale_V_chan[static_cast<int64_t>(h_kv) * 64 + d] = (amax > 0.0f) ? amax : 1.0f;
}

static __global__ __launch_bounds__(256) void sage_prefill_quant_v_int8_tiled_kernel(
    const uint16_t* __restrict__ V,
    int64_t stride_vs,
    int64_t stride_vh,
    const float* __restrict__ mean_V,
    const float* __restrict__ scale_V_chan,
    int8_t* __restrict__ V_int8_T,        // [H_kv, num_v64_blocks, 64, 64]
    float* __restrict__ scale_V_tile,     // [H_kv, num_v64_blocks]
    int S_kv,
    int num_v64_blocks) {

    __shared__ float smem_v[64][65];
    __shared__ float smem_warp_max[8];
    __shared__ float smem_amax;

    const int blk_idx = static_cast<int>(blockIdx.x);
    const int v64_blk = blk_idx % num_v64_blocks;
    const int h_kv = blk_idx / num_v64_blocks;

    const int tid = threadIdx.x;
    const int r_in_pass = tid >> 3;   // 0..31
    const int col = (tid & 7) * 8;
    const int kv_start = v64_blk * 64;

    float mv[8], inv_w[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        mv[i] = __ldg(mean_V + static_cast<int64_t>(h_kv) * 64 + col + i);
        float w = __ldg(scale_V_chan + static_cast<int64_t>(h_kv) * 64 + col + i);
        inv_w[i] = (w > 0.0f) ? (1.0f / w) : 0.0f;
    }

    float local_max = 0.0f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = p * 32 + r_in_pass;
        const int g_s = kv_start + r;
        if (g_s < S_kv) {
            RawVec8U16 raw = load_vec8_u16_aligned(
                V + static_cast<int64_t>(g_s) * stride_vs + static_cast<int64_t>(h_kv) * stride_vh + col);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float val = (bf16_bits_to_f32(raw.u[i]) - mv[i]) * inv_w[i];
                smem_v[r][col + i] = val;
                local_max = fmaxf(local_max, fabsf(val));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) smem_v[r][col + i] = 0.0f;
        }
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, mask));
    }
    if ((tid & 31) == 0) smem_warp_max[tid >> 5] = local_max;
    __syncthreads();

    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, smem_warp_max[w]);
        smem_amax = m;
        scale_V_tile[blk_idx] = m * (1.0f / 127.0f);
    }
    __syncthreads();

    const float amax = smem_amax;
    const float inv_s = compute_s8_inv_scale(amax);
    const int d_row_base = tid >> 3;       // 0..31
    const int s_col_base = (tid & 7) * 8;  // 0..56
    int8_t* tile_dst = V_int8_T + (static_cast<int64_t>(h_kv) * num_v64_blocks + v64_blk) * (64 * 64);

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int d_row = p * 32 + d_row_base;
        float tv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            tv[i] = smem_v[s_col_base + i][d_row];
        }
        uint2 packed = pack_f32x8_to_s8x8(tv, amax, inv_s);
        *reinterpret_cast<uint2*>(tile_dst + d_row * 64 + s_col_base) = packed;
    }
}

// Causal IMMA.8816 QK^T + IMMA.8816 PV Prefill Kernel (D = 64, smooth_v = true + exact Sink_LSE!)
// Writes O directly as [S_q, H_q, 64] (BSHD) ready for o_proj with zero transpose!
static __global__ __launch_bounds__(128, 4) void sm75_sage_prefill_imma_pv_sinks_kernel(
    const int8_t* __restrict__ Q_int8,        // [H_q, S_q_pad64, 64]
    const float* __restrict__ scale_Q,        // [H_q, S_q_pad64 / 16]
    const int8_t* __restrict__ K_int8,        // [H_kv, S_kv_pad64, 64]
    const float* __restrict__ scale_K_tile,   // [H_kv, num_kv_tiles_alloc]
    const int8_t* __restrict__ V_int8_T,      // [H_kv, num_kv_tiles_alloc, 64, 64]
    const float* __restrict__ scale_V_tile,   // [H_kv, num_kv_tiles_alloc]
    const float* __restrict__ scale_V_chan,   // [H_kv, 64]
    const float* __restrict__ mean_V,         // [H_kv, 64]
    const float* __restrict__ Sink_LSE,       // [H_q, S_q_pad64]
    void* __restrict__ O,                     // [S_q, H_q, 64]
    RawDtype out_t,
    int H_q,
    int H_kv,
    int gqa_ratio,
    int S_q,
    int S_kv,
    int S_q_pad64,
    int S_kv_pad64,
    int num_q_blocks,
    float sm_scale_log2e) {

    constexpr int D = 64;
    constexpr int Br = 64;
    constexpr int Bc = 64;
    constexpr int D_B16 = 32;
    constexpr int K_STEPS = 4;
    constexpr int BC_GROUPS = 2;
    constexpr int N_BC = 8;
    constexpr int KP_STEPS = 4;
    constexpr int D_TILES = 8;
    constexpr int D_GROUPS = 2;

    __shared__ alignas(16) uint16_t smem_k_b16[Bc * D_B16];
    __shared__ alignas(16) uint16_t smem_v_b16[D * 32];

    const int q_block = static_cast<int>(blockIdx.y);
    const int h_q = static_cast<int>(blockIdx.x);
    if (q_block >= num_q_blocks || h_q >= H_q) return;
    const int h_kv = h_q / gqa_ratio;
    const int q_start = q_block * Br;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int warp_q = warp_id * 16;
    const int qr0 = warp_q + group_id;
    const int qr1 = qr0 + 8;
    const int gq0 = q_start + qr0;
    const int gq1 = q_start + qr1;

    const int max_q_in_cta = min(q_start + Br - 1, S_q - 1);
    const int max_valid_k = min(S_kv - 1, max_q_in_cta);
    if (max_valid_k < 0) return;

    const int num_kv_tiles_alloc = S_kv_pad64 / Bc;
    const int8_t* k_head_s8 = K_int8 + static_cast<int64_t>(h_kv) * S_kv_pad64 * D;
    const float* scale_k_head = scale_K_tile + static_cast<int64_t>(h_kv) * num_kv_tiles_alloc;
    const int8_t* v_head_s8 = V_int8_T + static_cast<int64_t>(h_kv) * num_kv_tiles_alloc * (D * Bc);
    const float* scale_v_tile_head = scale_V_tile + static_cast<int64_t>(h_kv) * num_kv_tiles_alloc;

    const int s8_row_in_pass = tid >> 2;
    const int s8_vec_in_row = tid & 3;
    const int s8_col_bytes = s8_vec_in_row * 16;
    const int s8_col_b16 = s8_vec_in_row * 8;

    uint32_t q_frag[K_STEPS][2];
    float sq_log2e = 0.0f;
    {
        const int8_t* q_head_s8 = Q_int8 + static_cast<int64_t>(h_q) * S_q_pad64 * D;
        const float* scale_q_head = scale_Q + static_cast<int64_t>(h_q) * (S_q_pad64 / 16);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = p * 32 + s8_row_in_pass;
            uint4 qv = __ldg(reinterpret_cast<const uint4*>(
                q_head_s8 + static_cast<int64_t>(q_start + r) * D + s8_col_bytes));
            *reinterpret_cast<uint4*>(smem_k_b16 + swiz_b16_offset<D_B16>(r, s8_col_b16)) = qv;
        }
        __syncthreads();
        #pragma unroll
        for (int kd = 0; kd < K_STEPS; ++kd) {
            ldmatrix_x2(q_frag[kd], smem_k_b16 + swiz_b16_offset<D_B16>(warp_q + (lane & 15), kd * 8));
        }
        sq_log2e = __ldg(scale_q_head + q_block * 4 + warp_id) * sm_scale_log2e;
        __syncthreads();
    }

    const int num_kv_tiles = (max_valid_k + Bc) / Bc;
    {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = p * 32 + s8_row_in_pass;
            uint4 kv0 = __ldg(reinterpret_cast<const uint4*>(k_head_s8 + r * D + s8_col_bytes));
            *reinterpret_cast<uint4*>(smem_k_b16 + swiz_b16_offset<D_B16>(r, s8_col_b16)) = kv0;
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int d_r = p * 32 + s8_row_in_pass;
            uint4 vv0 = __ldg(reinterpret_cast<const uint4*>(v_head_s8 + d_r * Bc + s8_col_bytes));
            *reinterpret_cast<uint4*>(smem_v_b16 + swiz_b16_offset<32>(d_r, s8_col_b16)) = vv0;
        }
    }
    __syncthreads();

    float m_row0 = -INFINITY;
    float m_row1 = -INFINITY;
    float l_row0 = 0.0f;
    float l_row1 = 0.0f;
    float o_acc[D_TILES][4];
    #pragma unroll
    for (int nd = 0; nd < D_TILES; ++nd) {
        o_acc[nd][0] = 0.0f;
        o_acc[nd][1] = 0.0f;
        o_acc[nd][2] = 0.0f;
        o_acc[nd][3] = 0.0f;
    }

    for (int kt = 0; kt < num_kv_tiles; ++kt) {
        const int kv_start = kt * Bc;
        uint32_t p_frag_s8[KP_STEPS][2];
        float beta0 = 0.0f;
        float beta1 = 0.0f;
        {
            int32_t s_lo[N_BC][2];
            int32_t s_hi[N_BC][2];

            #pragma unroll
            for (int kd = 0; kd < K_STEPS; ++kd) {
                #pragma unroll
                for (int ng = 0; ng < BC_GROUPS; ++ng) {
                    uint32_t k_frag[4];
                    ldmatrix_x4(k_frag, smem_k_b16 + swiz_b16_offset<D_B16>(ng * 32 + lane, kd * 8));
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int nb = ng * 4 + ni;
                        if (kd == 0) {
                            const int32_t zero_i[2] = {0, 0};
                            mma_m8n8k16_s32(s_lo[nb], q_frag[0][0], k_frag[ni], zero_i);
                            mma_m8n8k16_s32(s_hi[nb], q_frag[0][1], k_frag[ni], zero_i);
                        } else {
                            mma_m8n8k16_s32(s_lo[nb], q_frag[kd][0], k_frag[ni], s_lo[nb]);
                            mma_m8n8k16_s32(s_hi[nb], q_frag[kd][1], k_frag[ni], s_hi[nb]);
                        }
                    }
                }
            }

            const float raw_ts = sq_log2e * __ldg(scale_k_head + kt);
            const float ts_exact = __uint_as_float(__float_as_uint(raw_ts) & ~3u);
            const float qk_bias = -12582912.0f * ts_exact;
            const bool check_bounds = (kv_start + (Bc - 1) > q_start) || (kv_start + Bc > S_kv);

            float s_f32[N_BC][4];
            #pragma unroll
            for (int nb = 0; nb < N_BC; ++nb) {
                s_f32[nb][0] = fmaf(__uint_as_float(static_cast<uint32_t>(s_lo[nb][0]) + 0x4B400000u), ts_exact, qk_bias);
                s_f32[nb][1] = fmaf(__uint_as_float(static_cast<uint32_t>(s_lo[nb][1]) + 0x4B400000u), ts_exact, qk_bias);
                s_f32[nb][2] = fmaf(__uint_as_float(static_cast<uint32_t>(s_hi[nb][0]) + 0x4B400000u), ts_exact, qk_bias);
                s_f32[nb][3] = fmaf(__uint_as_float(static_cast<uint32_t>(s_hi[nb][1]) + 0x4B400000u), ts_exact, qk_bias);

                if (check_bounds) {
                    const int gk0 = kv_start + nb * 8 + tid_in_grp * 2;
                    const int gk1 = gk0 + 1;
                    if (gk0 >= S_kv || gk0 > gq0) s_f32[nb][0] = -INFINITY;
                    if (gk1 >= S_kv || gk1 > gq0) s_f32[nb][1] = -INFINITY;
                    if (gk0 >= S_kv || gk0 > gq1) s_f32[nb][2] = -INFINITY;
                    if (gk1 >= S_kv || gk1 > gq1) s_f32[nb][3] = -INFINITY;
                }
            }

            float m_blk0 = -INFINITY;
            float m_blk1 = -INFINITY;
            #pragma unroll
            for (int nb = 0; nb < N_BC; ++nb) {
                m_blk0 = fmaxf(m_blk0, fmaxf(s_f32[nb][0], s_f32[nb][1]));
                m_blk1 = fmaxf(m_blk1, fmaxf(s_f32[nb][2], s_f32[nb][3]));
            }
            m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffffu, m_blk0, 1));
            m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffffu, m_blk0, 2));
            m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffffu, m_blk1, 1));
            m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffffu, m_blk1, 2));

            const float m_new0 = fmaxf(m_row0, m_blk0);
            const float m_new1 = fmaxf(m_row1, m_blk1);
            if (__any_sync(0xffffffffu, (m_blk0 > m_row0) || (m_blk1 > m_row1))) {
                const float alpha0 = (m_row0 == -INFINITY) ? 0.0f : fast_exp2f(m_row0 - m_new0);
                const float alpha1 = (m_row1 == -INFINITY) ? 0.0f : fast_exp2f(m_row1 - m_new1);
                l_row0 *= alpha0;
                l_row1 *= alpha1;
                #pragma unroll
                for (int nd = 0; nd < D_TILES; ++nd) {
                    o_acc[nd][0] *= alpha0;
                    o_acc[nd][1] *= alpha0;
                    o_acc[nd][2] *= alpha1;
                    o_acc[nd][3] *= alpha1;
                }
                m_row0 = m_new0;
                m_row1 = m_new1;
            }

            const float neg_ref0 = (m_blk0 == -INFINITY) ? 0.0f : -m_blk0;
            const float neg_ref1 = (m_blk1 == -INFINITY) ? 0.0f : -m_blk1;
            beta0 = (m_blk0 == -INFINITY || m_row0 == -INFINITY) ? 0.0f : (fast_exp2f(m_blk0 - m_row0) * (1.0f / 127.0f));
            beta1 = (m_blk1 == -INFINITY || m_row1 == -INFINITY) ? 0.0f : (fast_exp2f(m_blk1 - m_row1) * (1.0f / 127.0f));

            const int shfl_src_base = (lane & ~3) | ((tid_in_grp & 1) << 1);
            const uint32_t prmt_sel = (tid_in_grp < 2) ? 0x5410u : 0x7632u;
            int32_t sum_pq0 = 0;
            int32_t sum_pq1 = 0;
            #pragma unroll
            for (int kp = 0; kp < KP_STEPS; ++kp) {
                const int nb0 = kp * 2;
                const int nb1 = nb0 + 1;

                const uint32_t pe_lo0 = quant_p_u8_elem(s_f32[nb0][0] + neg_ref0);
                const uint32_t pe_lo1 = quant_p_u8_elem(s_f32[nb0][1] + neg_ref0);
                const uint32_t po_lo0 = quant_p_u8_elem(s_f32[nb1][0] + neg_ref0);
                const uint32_t po_lo1 = quant_p_u8_elem(s_f32[nb1][1] + neg_ref0);

                const uint32_t pe_hi0 = quant_p_u8_elem(s_f32[nb0][2] + neg_ref1);
                const uint32_t pe_hi1 = quant_p_u8_elem(s_f32[nb0][3] + neg_ref1);
                const uint32_t po_hi0 = quant_p_u8_elem(s_f32[nb1][2] + neg_ref1);
                const uint32_t po_hi1 = quant_p_u8_elem(s_f32[nb1][3] + neg_ref1);

                sum_pq0 += static_cast<int32_t>((pe_lo0 + pe_lo1) + (po_lo0 + po_lo1));
                sum_pq1 += static_cast<int32_t>((pe_hi0 + pe_hi1) + (po_hi0 + po_hi1));

                const uint32_t pack_lo = pe_lo0 | (pe_lo1 << 8) | (po_lo0 << 16) | (po_lo1 << 24);
                const uint32_t pack_hi = pe_hi0 | (pe_hi1 << 8) | (po_hi0 << 16) | (po_hi1 << 24);

                const uint32_t s_lo0 = __shfl_sync(0xffffffffu, pack_lo, shfl_src_base);
                const uint32_t s_lo1 = __shfl_sync(0xffffffffu, pack_lo, shfl_src_base + 1);
                p_frag_s8[kp][0] = __byte_perm(s_lo0, s_lo1, prmt_sel);

                const uint32_t s_hi0 = __shfl_sync(0xffffffffu, pack_hi, shfl_src_base);
                const uint32_t s_hi1 = __shfl_sync(0xffffffffu, pack_hi, shfl_src_base + 1);
                p_frag_s8[kp][1] = __byte_perm(s_hi0, s_hi1, prmt_sel);
            }

            sum_pq0 += __shfl_xor_sync(0xffffffffu, sum_pq0, 1);
            sum_pq0 += __shfl_xor_sync(0xffffffffu, sum_pq0, 2);
            sum_pq1 += __shfl_xor_sync(0xffffffffu, sum_pq1, 1);
            sum_pq1 += __shfl_xor_sync(0xffffffffu, sum_pq1, 2);
            l_row0 = fmaf(i32_to_f32_22b(sum_pq0), beta0, l_row0);
            l_row1 = fmaf(i32_to_f32_22b(sum_pq1), beta1, l_row1);
        }

        uint4 next_k[2];
        const bool has_next_kt = (kt + 1 < num_kv_tiles);
        if (has_next_kt) {
            const int next_kv_start = (kt + 1) * Bc;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r = p * 32 + s8_row_in_pass;
                next_k[p] = __ldg(reinterpret_cast<const uint4*>(
                    k_head_s8 + static_cast<int64_t>(next_kv_start + r) * D + s8_col_bytes));
            }
        }

        const float sv_kt = __ldg(scale_v_tile_head + kt);
        const float pv_scale0 = beta0 * sv_kt;
        const float pv_scale1 = beta1 * sv_kt;

        #pragma unroll
        for (int dg = 0; dg < D_GROUPS; ++dg) {
            int32_t acc_lo[4][2];
            int32_t acc_hi[4][2];
            #pragma unroll
            for (int kp = 0; kp < KP_STEPS; ++kp) {
                uint32_t v_frag[4];
                ldmatrix_x4(v_frag, smem_v_b16 + swiz_b16_offset<32>(dg * 32 + lane, kp * 8));
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (kp == 0) {
                        const int32_t zero_i[2] = {0, 0};
                        mma_m8n8k16_s32(acc_lo[ni], p_frag_s8[0][0], v_frag[ni], zero_i);
                        mma_m8n8k16_s32(acc_hi[ni], p_frag_s8[0][1], v_frag[ni], zero_i);
                    } else {
                        mma_m8n8k16_s32(acc_lo[ni], p_frag_s8[kp][0], v_frag[ni], acc_lo[ni]);
                        mma_m8n8k16_s32(acc_hi[ni], p_frag_s8[kp][1], v_frag[ni], acc_hi[ni]);
                    }
                }
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int nd = dg * 4 + ni;
                o_acc[nd][0] = fmaf(i32_to_f32_22b(acc_lo[ni][0]), pv_scale0, o_acc[nd][0]);
                o_acc[nd][1] = fmaf(i32_to_f32_22b(acc_lo[ni][1]), pv_scale0, o_acc[nd][1]);
                o_acc[nd][2] = fmaf(i32_to_f32_22b(acc_hi[ni][0]), pv_scale1, o_acc[nd][2]);
                o_acc[nd][3] = fmaf(i32_to_f32_22b(acc_hi[ni][1]), pv_scale1, o_acc[nd][3]);
            }
        }

        if (has_next_kt) {
            __syncthreads();
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r = p * 32 + s8_row_in_pass;
                *reinterpret_cast<uint4*>(smem_k_b16 + swiz_b16_offset<D_B16>(r, s8_col_b16)) = next_k[p];
            }
            const int8_t* v_tile_next = v_head_s8 + static_cast<int64_t>(kt + 1) * (D * Bc);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int d_r = p * 32 + s8_row_in_pass;
                uint4 vv = __ldg(reinterpret_cast<const uint4*>(v_tile_next + d_r * Bc + s8_col_bytes));
                *reinterpret_cast<uint4*>(smem_v_b16 + swiz_b16_offset<32>(d_r, s8_col_b16)) = vv;
            }
            __syncthreads();
        }
    }

    // Exact Sink + Smooth-V Epilogue:
    // O = (alpha_k / l_tot) * (o_acc * scale_V_chan) + (l_keys / l_tot) * mean_V
    const float sink0 = (Sink_LSE != nullptr && gq0 < S_q)
        ? __ldg(Sink_LSE + static_cast<int64_t>(h_q) * S_q_pad64 + gq0)
        : -INFINITY;
    const float sink1 = (Sink_LSE != nullptr && gq1 < S_q)
        ? __ldg(Sink_LSE + static_cast<int64_t>(h_q) * S_q_pad64 + gq1)
        : -INFINITY;

    const float m_tot0 = fmaxf(m_row0, sink0);
    const float alpha_k0 = (m_row0 == -INFINITY || m_tot0 == -INFINITY) ? 0.0f : fast_exp2f(m_row0 - m_tot0);
    const float w_sink0 = (sink0 == -INFINITY || m_tot0 == -INFINITY) ? 0.0f : fast_exp2f(sink0 - m_tot0);
    const float l_keys0 = l_row0 * alpha_k0;
    const float l_tot0 = l_keys0 + w_sink0;
    const float inv_l0 = (l_tot0 > 0.0f) ? (alpha_k0 / l_tot0) : 0.0f;
    const float mean_w0 = (l_tot0 > 0.0f) ? (l_keys0 / l_tot0) : 0.0f;

    const float m_tot1 = fmaxf(m_row1, sink1);
    const float alpha_k1 = (m_row1 == -INFINITY || m_tot1 == -INFINITY) ? 0.0f : fast_exp2f(m_row1 - m_tot1);
    const float w_sink1 = (sink1 == -INFINITY || m_tot1 == -INFINITY) ? 0.0f : fast_exp2f(sink1 - m_tot1);
    const float l_keys1 = l_row1 * alpha_k1;
    const float l_tot1 = l_keys1 + w_sink1;
    const float inv_l1 = (l_tot1 > 0.0f) ? (alpha_k1 / l_tot1) : 0.0f;
    const float mean_w1 = (l_tot1 > 0.0f) ? (l_keys1 / l_tot1) : 0.0f;

    const float* w_v_head = scale_V_chan + static_cast<int64_t>(h_kv) * D;
    const float* c_v_head = mean_V + static_cast<int64_t>(h_kv) * D;

    #pragma unroll
    for (int nd = 0; nd < D_TILES; ++nd) {
        const int out_c0 = nd * 8 + tid_in_grp * 2;
        const float2 wv = __ldg(reinterpret_cast<const float2*>(w_v_head + out_c0));
        const float2 cv = __ldg(reinterpret_cast<const float2*>(c_v_head + out_c0));
        if (gq0 < S_q) {
            store_typed_pair_f32(
                O, out_t, (static_cast<size_t>(gq0) * H_q + h_q) * D + out_c0,
                fmaf(o_acc[nd][0], inv_l0 * wv.x, mean_w0 * cv.x),
                fmaf(o_acc[nd][1], inv_l0 * wv.y, mean_w0 * cv.y));
        }
        if (gq1 < S_q) {
            store_typed_pair_f32(
                O, out_t, (static_cast<size_t>(gq1) * H_q + h_q) * D + out_c0,
                fmaf(o_acc[nd][2], inv_l1 * wv.x, mean_w1 * cv.x),
                fmaf(o_acc[nd][3], inv_l1 * wv.y, mean_w1 * cv.y));
        }
    }
}

// Lossless BF16 Causal Full-Attention Kernel for short prompts (S < 64) or exact reference
// Grid: (S_new, H_q), Block: 128 threads
static __global__ __launch_bounds__(128) void sm75_bf16_causal_short_prefill_kernel(
    const uint16_t* __restrict__ Q,       // [S_q, H_q, 64] BF16
    int64_t stride_qs,
    int64_t stride_qh,
    const uint16_t* __restrict__ K,       // [S_kv, H_kv, 64] BF16
    int64_t stride_ks,
    int64_t stride_kh,
    const uint16_t* __restrict__ V,       // [S_kv, H_kv, 64] BF16
    int64_t stride_vs,
    int64_t stride_vh,
    const float* __restrict__ sinks_f32,  // [H_q]
    void* __restrict__ O,                 // [S_q, H_q, 64]
    RawDtype out_t,
    int S_q,
    int H_q,
    int gqa_ratio,
    float sm_scale) {

    __shared__ float smem_q[64];
    __shared__ float smem_m[4];
    __shared__ float smem_l[4];
    __shared__ float smem_o[4][64];

    const int qs = static_cast<int>(blockIdx.x);
    const int h_q = static_cast<int>(blockIdx.y);
    if (qs >= S_q) return;
    const int h_kv = h_q / gqa_ratio;
    const int n_keys = qs + 1;

    const int tid = threadIdx.x;
    if (tid < 64) {
        uint16_t q_raw = __ldg(Q + static_cast<int64_t>(qs) * stride_qs + static_cast<int64_t>(h_q) * stride_qh + tid);
        smem_q[tid] = bf16_bits_to_f32(q_raw) * sm_scale;
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 2;

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int k = warp_id; k < n_keys; k += 4) {
        float dot_part = 0.0f;
        const uint16_t* kp = K + static_cast<int64_t>(k) * stride_ks + static_cast<int64_t>(h_kv) * stride_kh;
        uint32_t k_pair = __ldg(reinterpret_cast<const uint32_t*>(kp + d0));
        dot_part = fmaf(smem_q[d0], bf16_bits_to_f32(static_cast<uint16_t>(k_pair & 0xFFFFu)), dot_part);
        dot_part = fmaf(smem_q[d0 + 1], bf16_bits_to_f32(static_cast<uint16_t>(k_pair >> 16)), dot_part);
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            dot_part += __shfl_xor_sync(0xffffffffu, dot_part, mask);
        }
        float m_new = fmaxf(m_w, dot_part);
        float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
        float p = expf(dot_part - m_new);
        m_w = m_new;
        l_w = fmaf(l_w, alpha, p);

        const uint16_t* vp = V + static_cast<int64_t>(k) * stride_vs + static_cast<int64_t>(h_kv) * stride_vh;
        uint32_t v_pair = __ldg(reinterpret_cast<const uint32_t*>(vp + d0));
        acc0 = fmaf(acc0, alpha, p * bf16_bits_to_f32(static_cast<uint16_t>(v_pair & 0xFFFFu)));
        acc1 = fmaf(acc1, alpha, p * bf16_bits_to_f32(static_cast<uint16_t>(v_pair >> 16)));
    }

    if (lane == 0) {
        smem_m[warp_id] = m_w;
        smem_l[warp_id] = l_w;
    }
    smem_o[warp_id][d0] = acc0;
    smem_o[warp_id][d0 + 1] = acc1;
    __syncthreads();

    if (warp_id == 0) {
        float g_m = fmaxf(fmaxf(smem_m[0], smem_m[1]), fmaxf(smem_m[2], smem_m[3]));
        float s_val = (sinks_f32 != nullptr) ? __ldg(sinks_f32 + h_q) : -INFINITY;
        g_m = fmaxf(g_m, s_val);

        float denom = (s_val != -INFINITY && g_m != -INFINITY) ? expf(s_val - g_m) : 0.0f;
        float out0 = 0.0f;
        float out1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float mw = smem_m[w];
            if (mw != -INFINITY && g_m != -INFINITY) {
                float scale_w = expf(mw - g_m);
                denom = fmaf(smem_l[w], scale_w, denom);
                out0 = fmaf(smem_o[w][d0], scale_w, out0);
                out1 = fmaf(smem_o[w][d0 + 1], scale_w, out1);
            }
        }
        float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        store_typed_pair_f32(O, out_t, (static_cast<size_t>(qs) * H_q + h_q) * 64 + d0, out0 * inv_d, out1 * inv_d);
    }
}

// ===========================================================================
// 6. ATen-Free Host Launchers
// ===========================================================================

__host__ inline cudaError_t launch_paged_sage_kv_populate_slot_into(
    int slot_id,
    int start_pos,
    int S_new,
    const uint16_t* k_new_ptr,
    int64_t stride_ks,
    int64_t stride_kh,
    const uint16_t* v_new_ptr,
    int64_t stride_vs,
    int64_t stride_vh,
    PagedSageKVCacheView& cache,
    bool smooth_k,
    BumpWorkspace& ws,
    cudaStream_t stream) {

    if (S_new <= 0) return cudaSuccess;
    const int H_kv = cache.H_kv;
    float* slot_mean_k = cache.mean_k + static_cast<size_t>(slot_id) * H_kv * 64;

    if (smooth_k && start_pos == 0) {
        int splits = (S_new <= 128) ? 1 : std::min(32, std::min((S_new + 63) / 64, std::max(1, 288 / H_kv)));
        const float inv_s = 1.0f / static_cast<float>(S_new);
        if (splits == 1) {
            dim3 g(static_cast<unsigned int>(H_kv), 1);
            sage_mean_k_slot_partial_kernel<<<g, 256, 0, stream>>>(
                k_new_ptr, slot_mean_k, stride_ks, stride_kh, H_kv, S_new, 1, inv_s);
        } else {
            float* partial = ws.alloc<float>(static_cast<size_t>(H_kv) * splits * 64);
            if (!partial) return cudaErrorMemoryAllocation;
            dim3 g(static_cast<unsigned int>(H_kv), static_cast<unsigned int>(splits));
            sage_mean_k_slot_partial_kernel<<<g, 256, 0, stream>>>(
                k_new_ptr, partial, stride_ks, stride_kh, H_kv, S_new, splits, 1.0f);
            sage_mean_k_slot_reduce_kernel<<<static_cast<unsigned int>(H_kv), 64, 0, stream>>>(
                partial, slot_mean_k, splits, inv_s);
        }
    }

    const int first_page = start_pos >> 6;
    const int last_page = (start_pos + S_new - 1) >> 6;
    const int num_touched = last_page - first_page + 1;
    const int32_t* slot_pt = cache.page_table + static_cast<size_t>(slot_id) * cache.max_pages_per_seq;

    dim3 grid(static_cast<unsigned int>(num_touched), static_cast<unsigned int>(H_kv));
    if (smooth_k) {
        sm75_paged_sage_kv_populate_pages_kernel<true><<<grid, 256, 0, stream>>>(
            k_new_ptr, v_new_ptr, stride_ks, stride_kh, stride_vs, stride_vh,
            slot_pt, cache.max_pages_per_seq,
            cache.k_int8, cache.scale_k, cache.v_fp16, cache.scale_v, cache.shift_v,
            slot_mean_k, H_kv, start_pos, S_new, first_page);
    } else {
        sm75_paged_sage_kv_populate_pages_kernel<false><<<grid, 256, 0, stream>>>(
            k_new_ptr, v_new_ptr, stride_ks, stride_kh, stride_vs, stride_vh,
            slot_pt, cache.max_pages_per_seq,
            cache.k_int8, cache.scale_k, cache.v_fp16, cache.scale_v, cache.shift_v,
            nullptr, H_kv, start_pos, S_new, first_page);
    }
    return cudaGetLastError();
}

__host__ inline cudaError_t launch_paged_sage_decode_attn_into(
    const uint16_t* q_ptr,
    int64_t stride_qb,
    int64_t stride_qh,
    const DeviceDecodeState* d_state,
    const PagedSageKVCacheView& cache,
    const float* sinks_f32,
    void* out_ptr,
    RawDtype out_type,
    int B_active,
    int H_q,
    float sm_scale,
    bool smooth_k,
    int max_splits,
    BumpWorkspace& ws,
    cudaStream_t stream) {

    if (B_active <= 0) return cudaSuccess;
    const int H_kv = cache.H_kv;
    const int gqa_ratio = H_q / H_kv;
    const int num_q_tiles = (gqa_ratio + 15) / 16;
    const int total_q_rows = B_active * H_q;

    float* o_partial = ws.alloc<float>(static_cast<size_t>(max_splits) * total_q_rows * 64);
    float* lse_partial = ws.alloc<float>(static_cast<size_t>(max_splits) * total_q_rows);
    float* sink_lse = (sinks_f32 != nullptr) ? ws.alloc<float>(total_q_rows) : nullptr;
    if (!o_partial || !lse_partial || (sinks_f32 != nullptr && !sink_lse)) {
        return cudaErrorMemoryAllocation;
    }

    dim3 grid(static_cast<unsigned int>(B_active * H_kv * num_q_tiles), static_cast<unsigned int>(max_splits));
    const float sm_scale_log2e = sm_scale * LOG2E_F32;

    if (smooth_k) {
        sm75_paged_sage_splitkv_decode_kernel<true><<<grid, 128, 0, stream>>>(
            q_ptr, stride_qb, stride_qh, d_state,
            cache.page_table, cache.max_pages_per_seq,
            cache.k_int8, cache.scale_k, cache.v_fp16, cache.scale_v, cache.mean_k,
            sinks_f32, o_partial, lse_partial, sink_lse,
            B_active, H_q, H_kv, gqa_ratio, num_q_tiles, max_splits, sm_scale_log2e);
    } else {
        sm75_paged_sage_splitkv_decode_kernel<false><<<grid, 128, 0, stream>>>(
            q_ptr, stride_qb, stride_qh, d_state,
            cache.page_table, cache.max_pages_per_seq,
            cache.k_int8, cache.scale_k, cache.v_fp16, cache.scale_v, nullptr,
            sinks_f32, o_partial, lse_partial, sink_lse,
            B_active, H_q, H_kv, gqa_ratio, num_q_tiles, max_splits, sm_scale_log2e);
    }

    sm75_paged_sage_splitkv_combine_kernel<<<static_cast<unsigned int>(total_q_rows), 32, 0, stream>>>(
        o_partial, lse_partial, sink_lse, out_ptr, out_type, total_q_rows, max_splits);
    return cudaGetLastError();
}

__host__ inline cudaError_t launch_sage_prefill_imma_pv_sinks_into(
    const uint16_t* q_ptr,
    int64_t stride_qs,
    int64_t stride_qh,
    const uint16_t* k_ptr,
    int64_t stride_ks,
    int64_t stride_kh,
    const uint16_t* v_ptr,
    int64_t stride_vs,
    int64_t stride_vh,
    const float* slot_mean_k,   // [H_kv, 64] already populated by launch_paged_sage_kv_populate_slot_into!
    const float* sinks_f32,     // [H_q]
    void* out_ptr,              // [S, H_q * 64]
    RawDtype out_type,
    int S,
    int H_q,
    int H_kv,
    float sm_scale,
    BumpWorkspace& ws,
    cudaStream_t stream) {

    if (S <= 0) return cudaSuccess;
    const int gqa_ratio = H_q / H_kv;
    const int S_pad64 = ((S + 63) / 64) * 64;
    const int num_q16_blocks = S_pad64 / 16;
    const int num_k64_blocks = S_pad64 / 64;
    const float sm_scale_log2e = sm_scale * LOG2E_F32;

    int8_t* q_int8 = ws.alloc<int8_t>(static_cast<size_t>(H_q) * S_pad64 * 64);
    float* scale_q = ws.alloc<float>(static_cast<size_t>(H_q) * num_q16_blocks);
    float* sink_lse = (sinks_f32 != nullptr) ? ws.alloc<float>(static_cast<size_t>(H_q) * S_pad64) : nullptr;
    int8_t* k_int8 = ws.alloc<int8_t>(static_cast<size_t>(H_kv) * S_pad64 * 64);
    float* scale_k_tile = ws.alloc<float>(static_cast<size_t>(H_kv) * num_k64_blocks);

    const int max_by_seq = std::max(1, (S + 15) / 16);
    const int v_splits = std::min(32, std::min(max_by_seq, std::max(8, 288 / std::max(1, H_kv))));
    const int rows_per_split = (S + v_splits - 1) / v_splits;
    const int actual_splits = (S + rows_per_split - 1) / rows_per_split;

    float* partial_stats = ws.alloc<float>(static_cast<size_t>(H_kv) * actual_splits * 3 * 64);
    float* mean_v = ws.alloc<float>(static_cast<size_t>(H_kv) * 64);
    float* scale_v_chan = ws.alloc<float>(static_cast<size_t>(H_kv) * 64);
    int8_t* v_int8_t = ws.alloc<int8_t>(static_cast<size_t>(H_kv) * num_k64_blocks * 64 * 64);
    float* scale_v_tile = ws.alloc<float>(static_cast<size_t>(H_kv) * num_k64_blocks);

    if (!q_int8 || !scale_q || (sinks_f32 != nullptr && !sink_lse) ||
        !k_int8 || !scale_k_tile || !partial_stats || !mean_v || !scale_v_chan || !v_int8_t || !scale_v_tile) {
        return cudaErrorMemoryAllocation;
    }

    sage_prefill_quant_q_sinks_kernel<<<static_cast<unsigned int>(H_q * num_q16_blocks), 128, 0, stream>>>(
        q_ptr, stride_qs, stride_qh, slot_mean_k, sinks_f32, q_int8, scale_q, sink_lse,
        H_q, gqa_ratio, S, S_pad64, num_q16_blocks, sm_scale_log2e);

    sage_prefill_quant_k_tile64_kernel<<<static_cast<unsigned int>(H_kv * num_k64_blocks), 256, 0, stream>>>(
        k_ptr, stride_ks, stride_kh, slot_mean_k, k_int8, scale_k_tile,
        S, S_pad64, num_k64_blocks);

    dim3 g_vstats(static_cast<unsigned int>(H_kv), static_cast<unsigned int>(actual_splits));
    sage_prefill_v_stats_partial_kernel<<<g_vstats, 256, 0, stream>>>(
        v_ptr, stride_vs, stride_vh, partial_stats, S, actual_splits, rows_per_split);
    sage_prefill_v_stats_reduce_kernel<<<static_cast<unsigned int>(H_kv), 64, 0, stream>>>(
        partial_stats, mean_v, scale_v_chan, actual_splits, S);
    sage_prefill_quant_v_int8_tiled_kernel<<<static_cast<unsigned int>(H_kv * num_k64_blocks), 256, 0, stream>>>(
        v_ptr, stride_vs, stride_vh, mean_v, scale_v_chan, v_int8_t, scale_v_tile, S, num_k64_blocks);

    dim3 g_attn(static_cast<unsigned int>(H_q), static_cast<unsigned int>(num_k64_blocks));
    sm75_sage_prefill_imma_pv_sinks_kernel<<<g_attn, 128, 0, stream>>>(
        q_int8, scale_q, k_int8, scale_k_tile, v_int8_t, scale_v_tile, scale_v_chan, mean_v, sink_lse,
        out_ptr, out_type, H_q, H_kv, gqa_ratio, S, S, S_pad64, S_pad64, num_k64_blocks, sm_scale_log2e);

    return cudaGetLastError();
}

}  // namespace carbons_sage_raw
