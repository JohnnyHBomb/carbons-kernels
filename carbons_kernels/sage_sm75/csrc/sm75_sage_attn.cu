// SM 7.5 (Turing) SageAttention-1 + Incremental Pre-Quantized KV Cache + Split-KV Decode:
//   1. O(S*D) Vectorized Pre-Pass (LDG.E.128):
//      - Optional deterministic per-KV-head channel mean K-smoothing (K_tilde = K - mean_s(K))
//      - Symmetric INT8 quantization per 16-row Q warp-tile (BLK_Q=16) and 64-row K tile (BLK_K=64)
//        or per-token K scale in SageKVCache
//      - Lossless per-KV-head 2^E BF16->FP16 micro-scaling on V (skipped zero-copy when V is FP16)
//   2. Incremental SageKVCache Update Kernels:
//      - Single-launch fused K_int8 + V_fp16 append/update for S_new=1 decode (with lazy 2^E V rescale on outlier growth)
//      - Vectorized chunk update for prefill / speculative multi-token chunks
//   3. Fused Online-Softmax Attention Kernels:
//      - sm75_sage_attn_fwd_kernel: Br=64, Bc=64 prefill/DiT kernel (IMMA.8816.S8.S8 + HMMA.1688.F32)
//      - sm75_sage_splitkv_decode_kernel + sm75_sage_splitkv_combine_kernel:
//        GQA-grouped M=16 + 4-warp intra-CTA KV split + inter-CTA Split-KV LSE reduction with inline per-row Q INT8 quant

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <tuple>
#include "sm75_paged_sage_kv.cuh"

namespace {

constexpr int UNINIT_SHIFT_SENTINEL = INT_MIN;

enum class OutType : int {
    FP16 = 0,
    BF16 = 1,
    FP32 = 2,
};

struct alignas(16) RawVec8U16 {
    uint16_t u[8];
};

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

// Single-instruction Turing SFU base-2 exponential (MUFU.EX2, <2 ULP across normal FP32,
// flushes <= -126 and -INFINITY cleanly to +0.0f without IEEE subnormal branch divergence).
__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

// Bit-exact int32 -> float conversion for x in [-4194304, +4194303] (-2^22 .. 2^22 - 1)
// using Turing's full-rate INT32 (64/clk) + FP32 (64/clk) pipes instead of quarter-rate I2F (16/clk).
__device__ __forceinline__ float i32_to_f32_22b(int32_t x) {
    uint32_t bits = static_cast<uint32_t>(x) + 0x4B400000u;
    return __uint_as_float(bits) - 12582912.0f;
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

// Minimum shift such that max_abs * 2^(-shift) <= 65280 <= FP16_MAX (65504)
__device__ __forceinline__ int compute_bf16_min_safe_shift(uint16_t max_abs_bits) {
    if (max_abs_bits == 0u) {
        return UNINIT_SHIFT_SENTINEL;
    }
    int biased = static_cast<int>(max_abs_bits >> 7);
    int e_unbiased = (biased == 0) ? -126 : (biased - 127);
    int shift = e_unbiased - 15;
    return shift < -126 ? -126 : (shift > 113 ? 113 : shift);
}

// Headroom shift mapping max_abs into [8192, 16384) so 4x..8x future V growth needs zero rescaling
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

// Bank-conflict-free XOR swizzle for INT8 rows viewed as uint16_t[D/2] (D_B16 in {32, 64})
template <int D_B16>
__device__ __forceinline__ int swiz_b16_offset(int row, int col_b16) {
    if constexpr (D_B16 == 64) {
        return row * 64 + (col_b16 ^ ((row & 7) << 3));
    } else {
        static_assert(D_B16 == 32);
        return row * 32 + (col_b16 ^ (((row >> 1) & 3) << 3));
    }
}

// Bank-conflict-free XOR swizzle for FP16 rows half[D] (D in {64, 128})
template <int D>
__device__ __forceinline__ int swiz_hd_offset(int row, int col) {
    return row * D + (col ^ ((row & 7) << 3));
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

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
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

__device__ __forceinline__ RawVec8U16 load_strided_vec8_u16(
    const uint16_t* row_ptr, bool aligned16) {
    RawVec8U16 v{};
    if (aligned16) {
        *reinterpret_cast<uint4*>(&v) = __ldg(reinterpret_cast<const uint4*>(row_ptr));
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v.u[i] = __ldg(row_ptr + i);
        }
    }
    return v;
}

// ============================================================================
// 1. Deterministic Split-S FP32 Channel Mean of K for SageAttention K-Smoothing
// ============================================================================
template <int D, bool IS_BF16>
__global__ __launch_bounds__(256) void sage_k_channel_mean_partial_kernel(
    const uint16_t* __restrict__ K,
    float* __restrict__ out_buf,
    int64_t stride_kb, int64_t stride_kh, int64_t stride_ks,
    int H_kv, int S_kv, int splits, float final_scale, bool aligned_k) {

    constexpr int VECS_PER_ROW = D / 8;
    constexpr int ROWS_PER_STEP = 256 / VECS_PER_ROW;

    __shared__ float smem_sum[ROWS_PER_STEP][D];

    const int bh = blockIdx.x;
    const int split_id = blockIdx.y;
    const int b = bh / H_kv;
    const int h_kv = bh % H_kv;

    const int rows_per_split = (S_kv + splits - 1) / splits;
    const int s_start = split_id * rows_per_split;
    const int s_end = min(S_kv, s_start + rows_per_split);

    const int tid = threadIdx.x;
    const int row_off = tid / VECS_PER_ROW;
    const int vec_id = tid % VECS_PER_ROW;
    const int col = vec_id * 8;

    const uint16_t* k_head = K + static_cast<int64_t>(b) * stride_kb + static_cast<int64_t>(h_kv) * stride_kh;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = s_start + row_off; s < s_end; s += ROWS_PER_STEP) {
        RawVec8U16 raw = load_strided_vec8_u16(k_head + static_cast<int64_t>(s) * stride_ks + col, aligned_k);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += bits16_to_f32<IS_BF16>(raw.u[i]);
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        smem_sum[row_off][col + i] = acc[i];
    }
    __syncthreads();

    if (tid < D) {
        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_STEP; ++r) {
            sum += smem_sum[r][tid];
        }
        out_buf[(static_cast<int64_t>(bh) * splits + split_id) * D + tid] = sum * final_scale;
    }
}

template <int D>
__global__ __launch_bounds__(128) void sage_k_channel_mean_reduce_kernel(
    const float* __restrict__ partial_buf,
    float* __restrict__ mean_k,
    int splits,
    float inv_s_kv) {

    const int bh = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= D) {
        return;
    }
    const float* base = partial_buf + static_cast<int64_t>(bh) * splits * D + d;
    float sum = 0.0f;
    for (int sp = 0; sp < splits; ++sp) {
        sum += base[sp * D];
    }
    mean_k[static_cast<int64_t>(bh) * D + d] = sum * inv_s_kv;
}

// ============================================================================
// 2. Single-Pass Per-Warp-Tile (BLK_Q = 16) Symmetric INT8 Quantizer for Q
// ============================================================================
template <int D, bool IS_BF16>
__global__ __launch_bounds__((D == 128) ? 256 : 128) void sage_quant_q_int8_kernel(
    const uint16_t* __restrict__ Q,
    int8_t* __restrict__ Q_int8,
    float* __restrict__ scale_Q,
    int64_t stride_qb, int64_t stride_qh, int64_t stride_qs,
    int H_q, int S_q, int S_q_pad64, int num_q16_blocks, bool aligned_q) {

    constexpr int VECS_PER_ROW = D / 8;
    constexpr int THREADS = 16 * VECS_PER_ROW;
    constexpr int NUM_WARPS = THREADS / 32;

    __shared__ float smem_warp_max[NUM_WARPS];
    __shared__ float smem_amax;

    const int blk_idx = blockIdx.x;
    const int q16_blk = blk_idx % num_q16_blocks;
    const int bh = blk_idx / num_q16_blocks;
    const int b = bh / H_q;
    const int h_q = bh % H_q;

    const int tid = threadIdx.x;
    const int r_in_blk = tid / VECS_PER_ROW;
    const int vec_id = tid % VECS_PER_ROW;
    const int col = vec_id * 8;
    const int g_s = q16_blk * 16 + r_in_blk;

    float vf[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float local_max = 0.0f;

    if (g_s < S_q) {
        const uint16_t* q_row = Q + static_cast<int64_t>(b) * stride_qb +
                                static_cast<int64_t>(h_q) * stride_qh +
                                static_cast<int64_t>(g_s) * stride_qs + col;
        RawVec8U16 raw = load_strided_vec8_u16(q_row, aligned_q);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float val = bits16_to_f32<IS_BF16>(raw.u[i]);
            vf[i] = val;
            local_max = fmaxf(local_max, fabsf(val));
        }
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, mask));
    }
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        smem_warp_max[warp_id] = local_max;
    }
    __syncthreads();

    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            m = fmaxf(m, smem_warp_max[w]);
        }
        smem_amax = m;
        scale_Q[blk_idx] = m * (1.0f / 127.0f);
    }
    __syncthreads();

    const float amax = smem_amax;
    const float inv_s = (g_s < S_q) ? compute_s8_inv_scale(amax) : 0.0f;
    const float eff_amax = (g_s < S_q) ? amax : 0.0f;
    uint2 packed = pack_f32x8_to_s8x8(vf, eff_amax, inv_s);

    int8_t* dst = Q_int8 + (static_cast<int64_t>(bh) * S_q_pad64 + g_s) * D + col;
    *reinterpret_cast<uint2*>(dst) = packed;
}

// ============================================================================
// 3. Single-Pass Per-Tile (BLK_K = 64) Symmetric INT8 Quantizer for K (+ Smooth-K)
// ============================================================================
template <int D, bool IS_BF16, bool SMOOTH_K>
__global__ __launch_bounds__(256) void sage_quant_k_int8_kernel(
    const uint16_t* __restrict__ K,
    const float* __restrict__ mean_K,
    int8_t* __restrict__ K_int8,
    float* __restrict__ scale_K,
    int64_t stride_kb, int64_t stride_kh, int64_t stride_ks,
    int H_kv, int S_kv, int S_kv_pad64, int num_k64_blocks, bool aligned_k) {

    constexpr int VECS_PER_ROW = D / 8;
    constexpr int ROWS_PER_PASS = 256 / VECS_PER_ROW;
    constexpr int PASSES = 64 / ROWS_PER_PASS;

    __shared__ float smem_warp_max[8];
    __shared__ float smem_amax;

    const int blk_idx = blockIdx.x;
    const int k64_blk = blk_idx % num_k64_blocks;
    const int bh = blk_idx / num_k64_blocks;
    const int b = bh / H_kv;
    const int h_kv = bh % H_kv;

    const int tid = threadIdx.x;
    const int r_in_pass = tid / VECS_PER_ROW;
    const int vec_id = tid % VECS_PER_ROW;
    const int col = vec_id * 8;
    const int kv_start = k64_blk * 64;

    float mk[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (SMOOTH_K) {
        const float* mk_ptr = mean_K + static_cast<int64_t>(bh) * D + col;
        float4 lo = __ldg(reinterpret_cast<const float4*>(mk_ptr));
        float4 hi = __ldg(reinterpret_cast<const float4*>(mk_ptr + 4));
        mk[0] = lo.x; mk[1] = lo.y; mk[2] = lo.z; mk[3] = lo.w;
        mk[4] = hi.x; mk[5] = hi.y; mk[6] = hi.z; mk[7] = hi.w;
    }

    const uint16_t* k_head = K + static_cast<int64_t>(b) * stride_kb + static_cast<int64_t>(h_kv) * stride_kh;

    float vf[PASSES][8];
    float local_max = 0.0f;

    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int g_s = kv_start + p * ROWS_PER_PASS + r_in_pass;
        if (g_s < S_kv) {
            RawVec8U16 raw = load_strided_vec8_u16(
                k_head + static_cast<int64_t>(g_s) * stride_ks + col, aligned_k);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float val = bits16_to_f32<IS_BF16>(raw.u[i]);
                if constexpr (SMOOTH_K) {
                    val -= mk[i];
                }
                vf[p][i] = val;
                local_max = fmaxf(local_max, fabsf(val));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                vf[p][i] = 0.0f;
            }
        }
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, mask));
    }
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        smem_warp_max[warp_id] = local_max;
    }
    __syncthreads();

    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            m = fmaxf(m, smem_warp_max[w]);
        }
        smem_amax = m;
        scale_K[blk_idx] = m * (1.0f / 127.0f);
    }
    __syncthreads();

    const float amax = smem_amax;
    const float inv_s = compute_s8_inv_scale(amax);
    int8_t* dst_head = K_int8 + static_cast<int64_t>(bh) * S_kv_pad64 * D;

    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int g_s = kv_start + p * ROWS_PER_PASS + r_in_pass;
        const float eff_amax = (g_s < S_kv) ? amax : 0.0f;
        uint2 packed = pack_f32x8_to_s8x8(vf[p], eff_amax, inv_s);
        *reinterpret_cast<uint2*>(dst_head + static_cast<int64_t>(g_s) * D + col) = packed;
    }
}

// ============================================================================
// 4. Lossless Per-KV-Head 2^E BF16 -> FP16 Micro-Scaling Pre-Pass on V
// ============================================================================
template <int D>
__global__ __launch_bounds__(256) void sage_v_head_max_bf16_kernel(
    const uint16_t* __restrict__ V,
    uint32_t* __restrict__ head_max_u32,
    int64_t stride_vb, int64_t stride_vh, int64_t stride_vs,
    int H_kv, int S_kv, int splits, bool aligned_v) {

    constexpr int VECS_PER_ROW = D / 8;
    constexpr int ROWS_PER_STEP = 256 / VECS_PER_ROW;

    __shared__ uint32_t smem_warp_max[8];

    const int bh = blockIdx.x;
    const int split_id = blockIdx.y;
    const int b = bh / H_kv;
    const int h_kv = bh % H_kv;

    const int rows_per_split = (S_kv + splits - 1) / splits;
    const int s_start = split_id * rows_per_split;
    const int s_end = min(S_kv, s_start + rows_per_split);

    const int tid = threadIdx.x;
    const int row_off = tid / VECS_PER_ROW;
    const int vec_id = tid % VECS_PER_ROW;
    const int col = vec_id * 8;

    const uint16_t* v_head = V + static_cast<int64_t>(b) * stride_vb + static_cast<int64_t>(h_kv) * stride_vh;

    uint16_t local_max = 0u;
    for (int s = s_start + row_off; s < s_end; s += ROWS_PER_STEP) {
        RawVec8U16 raw = load_strided_vec8_u16(v_head + static_cast<int64_t>(s) * stride_vs + col, aligned_v);
        local_max = max(local_max, vec8_bf16_max_abs(raw));
    }

    uint32_t m32 = static_cast<uint32_t>(local_max);
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        m32 = max(m32, __shfl_xor_sync(0xffffffffu, m32, mask));
    }
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        smem_warp_max[warp_id] = m32;
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t cta_m = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            cta_m = max(cta_m, smem_warp_max[w]);
        }
        if (cta_m > 0u) {
            atomicMax(head_max_u32 + bh, cta_m);
        }
    }
}

template <int D>
__global__ __launch_bounds__(256) void sage_pack_v_pow2_bf16_kernel(
    const uint16_t* __restrict__ V,
    const uint32_t* __restrict__ head_max_u32,
    half* __restrict__ V_fp16,
    float* __restrict__ scale_V,
    int64_t stride_vb, int64_t stride_vh, int64_t stride_vs,
    int H_kv, int S_kv, int S_kv_pad64, int num_v64_blocks, bool aligned_v) {

    constexpr int VECS_PER_ROW = D / 8;
    constexpr int ROWS_PER_PASS = 256 / VECS_PER_ROW;
    constexpr int PASSES = 64 / ROWS_PER_PASS;

    const int blk_idx = blockIdx.x;
    const int v64_blk = blk_idx % num_v64_blocks;
    const int bh = blk_idx / num_v64_blocks;
    const int b = bh / H_kv;
    const int h_kv = bh % H_kv;

    const uint16_t max_bits = static_cast<uint16_t>(__ldg(head_max_u32 + bh));
    const int shift = compute_bf16_pow2_shift(max_bits);
    const float inv_s = (max_bits == 0u) ? 0.0f : exp2_clamped(-shift);

    if (v64_blk == 0 && threadIdx.x == 0) {
        scale_V[bh] = (max_bits == 0u) ? 0.0f : exp2_clamped(shift);
    }

    const int tid = threadIdx.x;
    const int r_in_pass = tid / VECS_PER_ROW;
    const int vec_id = tid % VECS_PER_ROW;
    const int col = vec_id * 8;
    const int v_start = v64_blk * 64;

    const uint16_t* v_head = V + static_cast<int64_t>(b) * stride_vb + static_cast<int64_t>(h_kv) * stride_vh;
    half* dst_head = V_fp16 + static_cast<int64_t>(bh) * S_kv_pad64 * D;

    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int g_s = v_start + p * ROWS_PER_PASS + r_in_pass;
        uint4 out_vec = make_uint4(0u, 0u, 0u, 0u);
        if (g_s < S_kv && max_bits != 0u) {
            RawVec8U16 raw = load_strided_vec8_u16(
                v_head + static_cast<int64_t>(g_s) * stride_vs + col, aligned_v);
            out_vec = convert_bf16vec8_to_fp16_scaled(raw, inv_s);
        }
        *reinterpret_cast<uint4*>(dst_head + static_cast<int64_t>(g_s) * D + col) = out_vec;
    }
}

// ============================================================================
// 4A-INT8. SageAttention-2 Per-Channel V Smoothing + Transposed Tile INT8 V Pre-Pass
// ============================================================================
template <int D, bool IS_BF16>
__global__ __launch_bounds__(256) void sage_v_channel_stats_partial_kernel(
    const uint16_t* __restrict__ V,
    float* __restrict__ partial_stats,  // [BH_kv, actual_splits, 3, D]: 0=sum, 1=min, 2=max
    int64_t stride_vb, int64_t stride_vh, int64_t stride_vs,
    int H_kv, int S_kv, int actual_splits, int rows_per_split, bool aligned_v) {

    constexpr int VECS_PER_ROW = D / 8;
    constexpr int ROWS_PER_STEP = 256 / VECS_PER_ROW;

    __shared__ float smem_red[ROWS_PER_STEP][D];

    const int bh = blockIdx.x;
    const int split_id = blockIdx.y;
    const int b = bh / H_kv;
    const int h_kv = bh % H_kv;

    const int s_start = split_id * rows_per_split;
    const int s_end = min(S_kv, s_start + rows_per_split);

    const int tid = threadIdx.x;
    const int row_off = tid / VECS_PER_ROW;
    const int vec_id = tid % VECS_PER_ROW;
    const int col = vec_id * 8;

    const uint16_t* v_head = V + static_cast<int64_t>(b) * stride_vb + static_cast<int64_t>(h_kv) * stride_vh;

    float sum_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float min_acc[8];
    float max_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        min_acc[i] = INFINITY;
        max_acc[i] = -INFINITY;
    }

    for (int s = s_start + row_off; s < s_end; s += ROWS_PER_STEP) {
        RawVec8U16 raw = load_strided_vec8_u16(v_head + static_cast<int64_t>(s) * stride_vs + col, aligned_v);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float val = bits16_to_f32<IS_BF16>(raw.u[i]);
            sum_acc[i] += val;
            min_acc[i] = fminf(min_acc[i], val);
            max_acc[i] = fmaxf(max_acc[i], val);
        }
    }

    float* out_base = partial_stats + (static_cast<int64_t>(bh) * actual_splits + split_id) * (3 * D);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        smem_red[row_off][col + i] = sum_acc[i];
    }
    __syncthreads();
    if (tid < D) {
        float s = 0.0f;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_STEP; ++r) {
            s += smem_red[r][tid];
        }
        out_base[0 * D + tid] = s;
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        smem_red[row_off][col + i] = min_acc[i];
    }
    __syncthreads();
    if (tid < D) {
        float mn = INFINITY;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_STEP; ++r) {
            mn = fminf(mn, smem_red[r][tid]);
        }
        out_base[1 * D + tid] = mn;
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        smem_red[row_off][col + i] = max_acc[i];
    }
    __syncthreads();
    if (tid < D) {
        float mx = -INFINITY;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_STEP; ++r) {
            mx = fmaxf(mx, smem_red[r][tid]);
        }
        out_base[2 * D + tid] = mx;
    }
}

template <int D, bool SMOOTH_V>
__global__ __launch_bounds__(128) void sage_v_channel_stats_reduce_kernel(
    const float* __restrict__ partial_stats,
    float* __restrict__ mean_V,
    float* __restrict__ scale_V_chan,
    int actual_splits,
    int rows_per_split,
    int S_kv) {

    const int bh = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= D) {
        return;
    }

    const float* bh_base = partial_stats + static_cast<int64_t>(bh) * actual_splits * (3 * D);

    float total_sum = 0.0f;
    float min_sp_mean = INFINITY;
    float max_sp_mean = -INFINITY;
    int min_sp_idx = 0;
    int max_sp_idx = 0;

    for (int sp = 0; sp < actual_splits; ++sp) {
        const float* sp_base = bh_base + sp * (3 * D);
        const float sp_sum = sp_base[0 * D + d];
        total_sum += sp_sum;
        if constexpr (SMOOTH_V) {
            const int s_start = sp * rows_per_split;
            const int s_cnt = min(S_kv, s_start + rows_per_split) - s_start;
            const float sp_mean = sp_sum / static_cast<float>(max(1, s_cnt));
            if (sp_mean < min_sp_mean) {
                min_sp_mean = sp_mean;
                min_sp_idx = sp;
            }
            if (sp_mean > max_sp_mean) {
                max_sp_mean = sp_mean;
                max_sp_idx = sp;
            }
        }
    }

    float c_v = 0.0f;
    float trimmed_c_v = 0.0f;
    if constexpr (SMOOTH_V) {
        const float ordinary_mean = total_sum / static_cast<float>(S_kv);
        c_v = ordinary_mean;
        trimmed_c_v = ordinary_mean;
        if (actual_splits >= 4) {
            float tr_sum = 0.0f;
            int tr_cnt = 0;
            for (int sp = 0; sp < actual_splits; ++sp) {
                if (sp == min_sp_idx || sp == max_sp_idx) {
                    continue;
                }
                const int s_start = sp * rows_per_split;
                const int s_cnt = min(S_kv, s_start + rows_per_split) - s_start;
                tr_sum += bh_base[sp * (3 * D) + d];
                tr_cnt += s_cnt;
            }
            if (tr_cnt > 0) {
                trimmed_c_v = tr_sum / static_cast<float>(tr_cnt);
            }
        }
    }

    // Check for extreme single-split outlier (>16x jump over 2nd-largest split deviation)
    float dev_max = 0.0f;
    float dev_2nd = 0.0f;
    const float ref_c = SMOOTH_V ? trimmed_c_v : 0.0f;
    for (int sp = 0; sp < actual_splits; ++sp) {
        const float* sp_base = bh_base + sp * (3 * D);
        const float sp_min = sp_base[1 * D + d];
        const float sp_max = sp_base[2 * D + d];
        const float dev = fmaxf(fabsf(sp_max - ref_c), fabsf(sp_min - ref_c));
        if (dev >= dev_max) {
            dev_2nd = dev_max;
            dev_max = dev;
        } else if (dev > dev_2nd) {
            dev_2nd = dev;
        }
    }

    const bool single_split_spike = (actual_splits >= 4) && (dev_max > 16.0f * fmaxf(dev_2nd, 1.0e-6f));
    if constexpr (SMOOTH_V) {
        if (single_split_spike) {
            c_v = trimmed_c_v;
        }
        mean_V[static_cast<int64_t>(bh) * D + d] = c_v;
    }

    float w_v = 0.0f;
    if (single_split_spike) {
        w_v = (dev_2nd > 1.0e-20f) ? dev_2nd : 1.0f;
    } else {
        float exact_amax = 0.0f;
        for (int sp = 0; sp < actual_splits; ++sp) {
            const float* sp_base = bh_base + sp * (3 * D);
            const float sp_min = sp_base[1 * D + d];
            const float sp_max = sp_base[2 * D + d];
            exact_amax = fmaxf(exact_amax, fmaxf(fabsf(sp_max - c_v), fabsf(sp_min - c_v)));
        }
        w_v = (exact_amax > 1.0e-20f) ? exact_amax : 1.0f;
    }
    scale_V_chan[static_cast<int64_t>(bh) * D + d] = w_v;
}

template <int D, bool IS_BF16, bool SMOOTH_V>
__global__ __launch_bounds__(256) void sage_quant_v_int8_tiled_kernel(
    const uint16_t* __restrict__ V,
    const float* __restrict__ mean_V,
    const float* __restrict__ scale_V_chan,
    int8_t* __restrict__ V_int8_T,      // [B, H_kv, num_v64_blocks, D, 64]
    float* __restrict__ scale_V_tile,   // [B, H_kv, num_v64_blocks]
    int64_t stride_vb, int64_t stride_vh, int64_t stride_vs,
    int H_kv, int S_kv, int num_v64_blocks, bool aligned_v) {

    constexpr int VECS_PER_ROW = D / 8;
    constexpr int ROWS_PER_PASS = 256 / VECS_PER_ROW;
    constexpr int PASSES = 64 / ROWS_PER_PASS;

    __shared__ alignas(16) int8_t smem_tr[D][80];  // +16B row padding avoids bank conflicts on transpose
    __shared__ float smem_warp_max[8];
    __shared__ float smem_amax;

    const int blk_idx = blockIdx.x;
    const int v64_blk = blk_idx % num_v64_blocks;
    const int bh = blk_idx / num_v64_blocks;
    const int b = bh / H_kv;
    const int h_kv = bh % H_kv;

    const int tid = threadIdx.x;
    const int r_in_pass = tid / VECS_PER_ROW;
    const int vec_id = tid % VECS_PER_ROW;
    const int col = vec_id * 8;
    const int v_start = v64_blk * 64;

    float cv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (SMOOTH_V) {
        const float* cv_ptr = mean_V + static_cast<int64_t>(bh) * D + col;
        float4 lo = __ldg(reinterpret_cast<const float4*>(cv_ptr));
        float4 hi = __ldg(reinterpret_cast<const float4*>(cv_ptr + 4));
        cv[0] = lo.x; cv[1] = lo.y; cv[2] = lo.z; cv[3] = lo.w;
        cv[4] = hi.x; cv[5] = hi.y; cv[6] = hi.z; cv[7] = hi.w;
    }

    float inv_wv[8];
    {
        const float* wv_ptr = scale_V_chan + static_cast<int64_t>(bh) * D + col;
        float4 lo = __ldg(reinterpret_cast<const float4*>(wv_ptr));
        float4 hi = __ldg(reinterpret_cast<const float4*>(wv_ptr + 4));
        inv_wv[0] = 1.0f / lo.x; inv_wv[1] = 1.0f / lo.y; inv_wv[2] = 1.0f / lo.z; inv_wv[3] = 1.0f / lo.w;
        inv_wv[4] = 1.0f / hi.x; inv_wv[5] = 1.0f / hi.y; inv_wv[6] = 1.0f / hi.z; inv_wv[7] = 1.0f / hi.w;
    }

    const uint16_t* v_head = V + static_cast<int64_t>(b) * stride_vb + static_cast<int64_t>(h_kv) * stride_vh;

    float vf[PASSES][8];
    float local_max = 0.0f;

    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int g_s = v_start + p * ROWS_PER_PASS + r_in_pass;
        if (g_s < S_kv) {
            RawVec8U16 raw = load_strided_vec8_u16(
                v_head + static_cast<int64_t>(g_s) * stride_vs + col, aligned_v);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float val = bits16_to_f32<IS_BF16>(raw.u[i]);
                if constexpr (SMOOTH_V) {
                    val -= cv[i];
                }
                val *= inv_wv[i];
                vf[p][i] = val;
                local_max = fmaxf(local_max, fabsf(val));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                vf[p][i] = 0.0f;
            }
        }
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, mask));
    }
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        smem_warp_max[warp_id] = local_max;
    }
    __syncthreads();

    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            m = fmaxf(m, smem_warp_max[w]);
        }
        smem_amax = m;
        scale_V_tile[blk_idx] = m * (1.0f / 127.0f);
    }
    __syncthreads();

    const float amax = smem_amax;
    const float inv_s = compute_s8_inv_scale(amax);

    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int r_local = p * ROWS_PER_PASS + r_in_pass;
        const int g_s = v_start + r_local;
        const float eff_amax = (g_s < S_kv) ? amax : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem_tr[col + i][r_local] = static_cast<int8_t>(quant_s8_elem(vf[p][i], eff_amax, inv_s));
        }
    }
    __syncthreads();

    int8_t* dst_tile = V_int8_T + static_cast<int64_t>(blk_idx) * (D * 64);
    constexpr int TOTAL_VEC16 = (D * 64) / 16;  // 512 (D=128) or 256 (D=64)
    #pragma unroll
    for (int idx = tid; idx < TOTAL_VEC16; idx += 256) {
        const int d_out = idx >> 2;
        const int k_off = (idx & 3) * 16;
        *reinterpret_cast<uint4*>(dst_tile + d_out * 64 + k_off) =
            *reinterpret_cast<const uint4*>(&smem_tr[d_out][k_off]);
    }
}

// ============================================================================
// 4B. Incremental SageKVCache Update Kernels (Single-Launch Decode + Chunk Prefill)
// ============================================================================

// Single-launch fused S_new=1 decode KV update:
//   - Warp 0 quantizes k_new[b, h_kv, 0, :] (minus frozen mean_K if SMOOTH_K) -> K_int8 + scale_K[pos]
//   - Warp 1 (plus all 4 warps on rare 2^E exponent growth) updates V_fp16 + scale_V / shift_V
template <int D, bool K_BF16, bool V_BF16, bool SMOOTH_K>
__global__ __launch_bounds__(128) void sage_kv_cache_append_one_kernel(
    const uint16_t* __restrict__ K_new,
    const uint16_t* __restrict__ V_new,
    const float* __restrict__ mean_K,
    int8_t* __restrict__ K_int8,
    float* __restrict__ scale_K,
    half* __restrict__ V_fp16,
    float* __restrict__ scale_V,
    int32_t* __restrict__ shift_V,
    int64_t stride_kb, int64_t stride_kh,
    int64_t stride_vb, int64_t stride_vh,
    int H_kv, int max_seq_pad64, int pos, int existing_seq_len,
    bool aligned_k, bool aligned_v) {

    constexpr int VECS_PER_ROW = D / 8;  // 8 (D=64) or 16 (D=128)

    const int bh = blockIdx.x;
    const int b = bh / H_kv;
    const int h_kv = bh % H_kv;
    const int tid = threadIdx.x;

    // 1. Warp 0 updates K_int8[bh, pos, :] and scale_K[bh, pos]
    if (tid < 32) {
        float vf[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float local_max = 0.0f;
        if (tid < VECS_PER_ROW) {
            const int col = tid * 8;
            const uint16_t* k_row = K_new + static_cast<int64_t>(b) * stride_kb +
                                    static_cast<int64_t>(h_kv) * stride_kh + col;
            RawVec8U16 raw = load_strided_vec8_u16(k_row, aligned_k);
            float mk[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (SMOOTH_K) {
                const float* mk_ptr = mean_K + static_cast<int64_t>(bh) * D + col;
                float4 lo = __ldg(reinterpret_cast<const float4*>(mk_ptr));
                float4 hi = __ldg(reinterpret_cast<const float4*>(mk_ptr + 4));
                mk[0] = lo.x; mk[1] = lo.y; mk[2] = lo.z; mk[3] = lo.w;
                mk[4] = hi.x; mk[5] = hi.y; mk[6] = hi.z; mk[7] = hi.w;
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float val = bits16_to_f32<K_BF16>(raw.u[i]);
                if constexpr (SMOOTH_K) {
                    val -= mk[i];
                }
                vf[i] = val;
                local_max = fmaxf(local_max, fabsf(val));
            }
        }
        #pragma unroll
        for (int mask = (VECS_PER_ROW >> 1); mask >= 1; mask >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, mask));
        }
        if (tid == 0) {
            scale_K[static_cast<int64_t>(bh) * max_seq_pad64 + pos] = local_max * (1.0f / 127.0f);
        }
        if (tid < VECS_PER_ROW) {
            const int col = tid * 8;
            const float inv_s = compute_s8_inv_scale(local_max);
            uint2 packed = pack_f32x8_to_s8x8(vf, local_max, inv_s);
            int8_t* dst = K_int8 + (static_cast<int64_t>(bh) * max_seq_pad64 + pos) * D + col;
            *reinterpret_cast<uint2*>(dst) = packed;
        }
    }

    // 2. Update V_fp16[bh, pos, :] (+ lazy in-place 2^E rescale if BF16 exponent grows)
    if constexpr (!V_BF16) {
        if (tid >= 32 && tid < 32 + VECS_PER_ROW) {
            const int lane_v = tid - 32;
            const int col = lane_v * 8;
            const uint16_t* v_row = V_new + static_cast<int64_t>(b) * stride_vb +
                                    static_cast<int64_t>(h_kv) * stride_vh + col;
            RawVec8U16 raw = load_strided_vec8_u16(v_row, aligned_v);
            half* dst = V_fp16 + (static_cast<int64_t>(bh) * max_seq_pad64 + pos) * D + col;
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&raw);
            if (lane_v == 0 && shift_V[bh] == UNINIT_SHIFT_SENTINEL) {
                shift_V[bh] = 0;
                scale_V[bh] = 1.0f;
            }
        }
    } else {
        __shared__ int smem_ctrl[3];  // [need_rescale, old_shift, active_shift]
        RawVec8U16 raw_v{};
        uint32_t vmax = 0u;

        if (tid >= 32 && tid < 32 + VECS_PER_ROW) {
            const int lane_v = tid - 32;
            const int col = lane_v * 8;
            const uint16_t* v_row = V_new + static_cast<int64_t>(b) * stride_vb +
                                    static_cast<int64_t>(h_kv) * stride_vh + col;
            raw_v = load_strided_vec8_u16(v_row, aligned_v);
            vmax = static_cast<uint32_t>(vec8_bf16_max_abs(raw_v));
        }
        if (tid >= 32 && tid < 64) {
            #pragma unroll
            for (int mask = (VECS_PER_ROW >> 1); mask >= 1; mask >>= 1) {
                vmax = max(vmax, __shfl_xor_sync(0xffffffffu, vmax, mask));
            }
            if (tid == 32) {
                int cur_shift = shift_V[bh];
                int active_shift = (cur_shift == UNINIT_SHIFT_SENTINEL) ? 0 : cur_shift;
                int need_rescale = 0;
                if (vmax > 0u) {
                    const uint16_t max_u16 = static_cast<uint16_t>(vmax);
                    const int min_req = compute_bf16_min_safe_shift(max_u16);
                    const int pref = compute_bf16_headroom_shift(max_u16);
                    if (cur_shift == UNINIT_SHIFT_SENTINEL) {
                        active_shift = pref;
                        shift_V[bh] = active_shift;
                        scale_V[bh] = exp2_clamped(active_shift);
                    } else if (min_req > cur_shift) {
                        active_shift = pref;
                        need_rescale = (existing_seq_len > 0) ? 1 : 0;
                        shift_V[bh] = active_shift;
                        scale_V[bh] = exp2_clamped(active_shift);
                    }
                } else if (cur_shift == UNINIT_SHIFT_SENTINEL) {
                    scale_V[bh] = 0.0f;
                }
                smem_ctrl[0] = need_rescale;
                smem_ctrl[1] = cur_shift;
                smem_ctrl[2] = active_shift;
            }
        }
        __syncthreads();

        if (smem_ctrl[0] != 0) {
            const float factor = exp2_clamped(smem_ctrl[1] - smem_ctrl[2]);
            constexpr int ROWS_STEP = 128 / VECS_PER_ROW;
            const int r_off = tid / VECS_PER_ROW;
            const int col = (tid % VECS_PER_ROW) * 8;
            half* head_v = V_fp16 + static_cast<int64_t>(bh) * max_seq_pad64 * D;
            for (int s = r_off; s < existing_seq_len; s += ROWS_STEP) {
                if (s != pos) {
                    uint4* ptr = reinterpret_cast<uint4*>(head_v + static_cast<int64_t>(s) * D + col);
                    *ptr = rescale_fp16vec8_f32(*ptr, factor);
                }
            }
            __syncthreads();
        }

        if (tid >= 32 && tid < 32 + VECS_PER_ROW) {
            const int lane_v = tid - 32;
            const int col = lane_v * 8;
            const float inv_s = (vmax == 0u) ? 0.0f : exp2_clamped(-smem_ctrl[2]);
            uint4 out_vec = (vmax == 0u) ? make_uint4(0u, 0u, 0u, 0u) : convert_bf16vec8_to_fp16_scaled(raw_v, inv_s);
            half* dst = V_fp16 + (static_cast<int64_t>(bh) * max_seq_pad64 + pos) * D + col;
            *reinterpret_cast<uint4*>(dst) = out_vec;
        }
    }
}

// Per-token K INT8 quantizer for multi-token prefill / chunk updates into SageKVCache
template <int D, bool K_BF16, bool SMOOTH_K>
__global__ __launch_bounds__((D == 128) ? 256 : 128) void sage_kv_cache_quant_k_chunk_kernel(
    const uint16_t* __restrict__ K_new,
    const float* __restrict__ mean_K,
    int8_t* __restrict__ K_int8,
    float* __restrict__ scale_K,
    int64_t stride_kb, int64_t stride_kh, int64_t stride_ks,
    int H_kv, int S_new, int max_seq_pad64, int pos, int blocks_per_head, bool aligned_k) {

    constexpr int VECS_PER_ROW = D / 8;  // 8 or 16 threads per row, 16 rows per CTA
    const int blk_idx = blockIdx.x;
    const int s_blk = blk_idx % blocks_per_head;
    const int bh = blk_idx / blocks_per_head;
    const int b = bh / H_kv;
    const int h_kv = bh % H_kv;

    const int tid = threadIdx.x;
    const int r_in_blk = tid / VECS_PER_ROW;
    const int vec_id = tid % VECS_PER_ROW;
    const int col = vec_id * 8;
    const int s_local = s_blk * 16 + r_in_blk;
    if (s_local >= S_new) {
        return;
    }

    const uint16_t* k_row = K_new + static_cast<int64_t>(b) * stride_kb +
                            static_cast<int64_t>(h_kv) * stride_kh +
                            static_cast<int64_t>(s_local) * stride_ks + col;
    RawVec8U16 raw = load_strided_vec8_u16(k_row, aligned_k);

    float mk[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (SMOOTH_K) {
        const float* mk_ptr = mean_K + static_cast<int64_t>(bh) * D + col;
        float4 lo = __ldg(reinterpret_cast<const float4*>(mk_ptr));
        float4 hi = __ldg(reinterpret_cast<const float4*>(mk_ptr + 4));
        mk[0] = lo.x; mk[1] = lo.y; mk[2] = lo.z; mk[3] = lo.w;
        mk[4] = hi.x; mk[5] = hi.y; mk[6] = hi.z; mk[7] = hi.w;
    }

    float vf[8];
    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float val = bits16_to_f32<K_BF16>(raw.u[i]);
        if constexpr (SMOOTH_K) {
            val -= mk[i];
        }
        vf[i] = val;
        local_max = fmaxf(local_max, fabsf(val));
    }

    #pragma unroll
    for (int mask = (VECS_PER_ROW >> 1); mask >= 1; mask >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, mask));
    }

    const int dst_pos = pos + s_local;
    if (vec_id == 0) {
        scale_K[static_cast<int64_t>(bh) * max_seq_pad64 + dst_pos] = local_max * (1.0f / 127.0f);
    }
    const float inv_s = compute_s8_inv_scale(local_max);
    uint2 packed = pack_f32x8_to_s8x8(vf, local_max, inv_s);
    int8_t* dst = K_int8 + (static_cast<int64_t>(bh) * max_seq_pad64 + dst_pos) * D + col;
    *reinterpret_cast<uint2*>(dst) = packed;
}

template <int D>
__global__ __launch_bounds__(256) void sage_kv_cache_update_v_scale_and_rescale_kernel(
    const uint32_t* __restrict__ chunk_max_u32,
    half* __restrict__ V_fp16,
    float* __restrict__ scale_V,
    int32_t* __restrict__ shift_V,
    int max_seq_pad64, int pos, int S_new, int existing_seq_len) {

    constexpr int VECS_PER_ROW = D / 8;
    constexpr int ROWS_STEP = 256 / VECS_PER_ROW;

    __shared__ int smem_ctrl[3];
    const int bh = blockIdx.x;
    const int tid = threadIdx.x;

    if (tid == 0) {
        const uint16_t max_u16 = static_cast<uint16_t>(chunk_max_u32[bh]);
        int cur_shift = shift_V[bh];
        int active_shift = (cur_shift == UNINIT_SHIFT_SENTINEL) ? 0 : cur_shift;
        int need_rescale = 0;
        if (max_u16 > 0u) {
            const int min_req = compute_bf16_min_safe_shift(max_u16);
            const int pref = compute_bf16_headroom_shift(max_u16);
            if (cur_shift == UNINIT_SHIFT_SENTINEL) {
                active_shift = pref;
                shift_V[bh] = active_shift;
                scale_V[bh] = exp2_clamped(active_shift);
            } else if (min_req > cur_shift) {
                active_shift = pref;
                need_rescale = (existing_seq_len > 0) ? 1 : 0;
                shift_V[bh] = active_shift;
                scale_V[bh] = exp2_clamped(active_shift);
            }
        } else if (cur_shift == UNINIT_SHIFT_SENTINEL) {
            scale_V[bh] = 0.0f;
        }
        smem_ctrl[0] = need_rescale;
        smem_ctrl[1] = cur_shift;
        smem_ctrl[2] = active_shift;
    }
    __syncthreads();

    if (smem_ctrl[0] != 0) {
        const float factor = exp2_clamped(smem_ctrl[1] - smem_ctrl[2]);
        const int r_off = tid / VECS_PER_ROW;
        const int col = (tid % VECS_PER_ROW) * 8;
        half* head_v = V_fp16 + static_cast<int64_t>(bh) * max_seq_pad64 * D;
        for (int s = r_off; s < existing_seq_len; s += ROWS_STEP) {
            if (s < pos || s >= pos + S_new) {
                uint4* ptr = reinterpret_cast<uint4*>(head_v + static_cast<int64_t>(s) * D + col);
                *ptr = rescale_fp16vec8_f32(*ptr, factor);
            }
        }
    }
}

template <int D, bool V_BF16>
__global__ __launch_bounds__(256) void sage_kv_cache_pack_v_chunk_kernel(
    const uint16_t* __restrict__ V_new,
    const int32_t* __restrict__ shift_V,
    float* __restrict__ scale_V,
    int32_t* __restrict__ shift_V_mut,
    half* __restrict__ V_fp16,
    int64_t stride_vb, int64_t stride_vh, int64_t stride_vs,
    int H_kv, int S_new, int max_seq_pad64, int pos, int blocks_per_head, bool aligned_v) {

    constexpr int VECS_PER_ROW = D / 8;
    constexpr int ROWS_PER_CTA = 256 / VECS_PER_ROW;

    const int blk_idx = blockIdx.x;
    const int s_blk = blk_idx % blocks_per_head;
    const int bh = blk_idx / blocks_per_head;
    const int b = bh / H_kv;
    const int h_kv = bh % H_kv;

    const int tid = threadIdx.x;
    const int r_in_blk = tid / VECS_PER_ROW;
    const int vec_id = tid % VECS_PER_ROW;
    const int col = vec_id * 8;
    const int s_local = s_blk * ROWS_PER_CTA + r_in_blk;

    if constexpr (!V_BF16) {
        if (s_blk == 0 && tid == 0 && shift_V[bh] == UNINIT_SHIFT_SENTINEL) {
            shift_V_mut[bh] = 0;
            scale_V[bh] = 1.0f;
        }
    }
    if (s_local >= S_new) {
        return;
    }

    const uint16_t* v_row = V_new + static_cast<int64_t>(b) * stride_vb +
                            static_cast<int64_t>(h_kv) * stride_vh +
                            static_cast<int64_t>(s_local) * stride_vs + col;
    RawVec8U16 raw = load_strided_vec8_u16(v_row, aligned_v);
    uint4 out_vec;
    if constexpr (!V_BF16) {
        out_vec = *reinterpret_cast<const uint4*>(&raw);
    } else {
        const int sh = __ldg(shift_V + bh);
        if (sh == UNINIT_SHIFT_SENTINEL) {
            out_vec = make_uint4(0u, 0u, 0u, 0u);
        } else {
            out_vec = convert_bf16vec8_to_fp16_scaled(raw, exp2_clamped(-sh));
        }
    }
    half* dst = V_fp16 + (static_cast<int64_t>(bh) * max_seq_pad64 + pos + s_local) * D + col;
    *reinterpret_cast<uint4*>(dst) = out_vec;
}

// ============================================================================
// 5. Fused SM 7.5 SageAttention-1 Forward Kernel (IMMA.8816.S8.S8 + HMMA.1688.F32)
// ============================================================================
template <int D, bool V_PADDED>
__device__ __forceinline__ void load_v_fp16_tile_to_smem(
    const half* __restrict__ v_head,
    int64_t stride_vs,
    int kv_start,
    int S_kv,
    half* __restrict__ smem_v,
    bool aligned_v) {

    constexpr int THREADS = 128;
    constexpr int VECS_PER_ROW = D / 8;
    constexpr int ROWS_PER_PASS = THREADS / VECS_PER_ROW;
    constexpr int PASSES = 64 / ROWS_PER_PASS;

    const int tid = threadIdx.x;
    const int r_in_pass = tid / VECS_PER_ROW;
    const int vec_id = tid % VECS_PER_ROW;
    const int col = vec_id * 8;

    if constexpr (V_PADDED) {
        if (kv_start + 64 <= S_kv) {
            #pragma unroll
            for (int p = 0; p < PASSES; ++p) {
                const int r = p * ROWS_PER_PASS + r_in_pass;
                const uint4 vec = __ldg(reinterpret_cast<const uint4*>(
                    v_head + static_cast<int64_t>(kv_start + r) * D + col));
                *reinterpret_cast<uint4*>(smem_v + swiz_hd_offset<D>(r, col)) = vec;
            }
        } else {
            #pragma unroll
            for (int p = 0; p < PASSES; ++p) {
                const int r = p * ROWS_PER_PASS + r_in_pass;
                const int g_s = kv_start + r;
                const uint4 vec = (g_s < S_kv)
                    ? __ldg(reinterpret_cast<const uint4*>(v_head + static_cast<int64_t>(g_s) * D + col))
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(smem_v + swiz_hd_offset<D>(r, col)) = vec;
            }
        }
    } else {
        if (aligned_v && (kv_start + 64 <= S_kv)) {
            #pragma unroll
            for (int p = 0; p < PASSES; ++p) {
                const int r = p * ROWS_PER_PASS + r_in_pass;
                const uint4 vec = __ldg(reinterpret_cast<const uint4*>(
                    v_head + static_cast<int64_t>(kv_start + r) * stride_vs + col));
                *reinterpret_cast<uint4*>(smem_v + swiz_hd_offset<D>(r, col)) = vec;
            }
        } else {
            #pragma unroll
            for (int p = 0; p < PASSES; ++p) {
                const int r = p * ROWS_PER_PASS + r_in_pass;
                const int g_s = kv_start + r;
                uint4 vec = make_uint4(0u, 0u, 0u, 0u);
                if (g_s < S_kv) {
                    const half* row_ptr = v_head + static_cast<int64_t>(g_s) * stride_vs + col;
                    if (aligned_v) {
                        vec = __ldg(reinterpret_cast<const uint4*>(row_ptr));
                    } else {
                        half tmp[8];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            tmp[i] = __ldg(row_ptr + i);
                        }
                        vec = *reinterpret_cast<const uint4*>(tmp);
                    }
                }
                *reinterpret_cast<uint4*>(smem_v + swiz_hd_offset<D>(r, col)) = vec;
            }
        }
    }
}

__device__ __forceinline__ void store_attn_out_pair(
    void* O, OutType out_t, int64_t offset_elems, float v0, float v1) {
    if (out_t == OutType::BF16) {
        *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(O) + offset_elems) =
            __floats2bfloat162_rn(v0, v1);
    } else if (out_t == OutType::FP16) {
        *reinterpret_cast<__half2*>(static_cast<half*>(O) + offset_elems) =
            __floats2half2_rn(v0, v1);
    } else {
        *reinterpret_cast<float2*>(static_cast<float*>(O) + offset_elems) =
            make_float2(v0, v1);
    }
}

template <bool CAUSAL>
__device__ __forceinline__ bool decode_sage_fwd_cta(
    int gqa_ratio, int num_q_blocks, int group_q,
    int& b, int& h_q, int& h_kv, int& q_block) {
    b = static_cast<int>(blockIdx.z);
    if constexpr (!CAUSAL) {
        const int qg = static_cast<int>(blockIdx.x);
        q_block = qg / gqa_ratio;
        h_kv = static_cast<int>(blockIdx.y);
        h_q = h_kv * gqa_ratio + (qg % gqa_ratio);
        return q_block < num_q_blocks;
    } else {
        const int x = static_cast<int>(blockIdx.x);
        const int span = group_q * gqa_ratio;
        h_kv = x / span;
        const int rem = x % span;
        const int q_in_band = rem / gqa_ratio;
        h_q = h_kv * gqa_ratio + (rem % gqa_ratio);
        const int band_rev = static_cast<int>(blockIdx.y);
        q_block = (num_q_blocks - 1) - (band_rev * group_q + q_in_band);
        return q_block >= 0;
    }
}

template <int D, bool CAUSAL, bool V_PADDED, bool PER_TOKEN_SK = false>
__global__ __launch_bounds__(128, (D == 128) ? 2 : 4) void sm75_sage_attn_fwd_kernel(
    const int8_t* __restrict__ Q_int8,
    const float* __restrict__ scale_Q,
    const int8_t* __restrict__ K_int8,
    const float* __restrict__ scale_K,
    const half* __restrict__ V_fp16,
    const float* __restrict__ scale_V,
    void* __restrict__ O,
    OutType out_t,
    int64_t stride_vb, int64_t stride_vh, int64_t stride_vs,
    int H_q, int H_kv, int gqa_ratio,
    int S_q, int S_kv, int S_q_pad64, int S_kv_pad64,
    int num_q_blocks, int group_q,
    int causal_q_offset,
    float sm_scale_log2e,
    bool aligned_v) {

    constexpr int Br = 64;
    constexpr int Bc = 64;
    constexpr int THREADS = 128;
    constexpr int D_B16 = D / 2;
    constexpr int K_STEPS = D / 16;
    constexpr int BC_GROUPS = Bc / 32;
    constexpr int N_BC = Bc / 8;
    constexpr int D_TILES = D / 8;
    constexpr int D_GROUPS = D / 32;

    constexpr int S8_VECS_PER_ROW = D / 16;
    constexpr int S8_ROWS_PER_PASS = THREADS / S8_VECS_PER_ROW;
    constexpr int S8_PASSES = 64 / S8_ROWS_PER_PASS;

    __shared__ alignas(16) half smem_buf[Bc * D];
    __shared__ float smem_sk[PER_TOKEN_SK ? Bc : 1];
    uint16_t* const smem_s8_b16 = reinterpret_cast<uint16_t*>(smem_buf);

    int b = 0, h_q = 0, h_kv = 0, q_block = 0;
    if (!decode_sage_fwd_cta<CAUSAL>(gqa_ratio, num_q_blocks, group_q, b, h_q, h_kv, q_block)) {
        return;
    }
    const int q_start = q_block * Br;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int sub_m = lane >> 3;
    const int sub_k = lane & 7;

    const int warp_q = warp_id * 16;
    const int qr0 = warp_q + group_id;
    const int qr1 = qr0 + 8;
    const int gq0 = q_start + qr0;
    const int gq1 = q_start + qr1;
    const int gq0_c = gq0 + causal_q_offset;
    const int gq1_c = gq1 + causal_q_offset;

    const int max_q_in_cta = min(q_start + Br - 1, S_q - 1) + causal_q_offset;
    const int max_valid_k = CAUSAL ? min(S_kv - 1, max_q_in_cta) : (S_kv - 1);

    const int64_t o_head_off = (static_cast<int64_t>(b) * H_q + h_q) * S_q * D;
    if (max_valid_k < 0) {
        #pragma unroll
        for (int nd = 0; nd < D_TILES; ++nd) {
            const int out_c0 = nd * 8 + tid_in_grp * 2;
            if (gq0 < S_q) {
                store_attn_out_pair(O, out_t, o_head_off + static_cast<int64_t>(gq0) * D + out_c0, 0.0f, 0.0f);
            }
            if (gq1 < S_q) {
                store_attn_out_pair(O, out_t, o_head_off + static_cast<int64_t>(gq1) * D + out_c0, 0.0f, 0.0f);
            }
        }
        return;
    }

    const int64_t bh_q = static_cast<int64_t>(b) * H_q + h_q;
    const int64_t bh_kv = static_cast<int64_t>(b) * H_kv + h_kv;
    const int8_t* q_head_s8 = Q_int8 + bh_q * S_q_pad64 * D;
    const float* scale_q_head = scale_Q + bh_q * (S_q_pad64 / 16);
    const int8_t* k_head_s8 = K_int8 + bh_kv * S_kv_pad64 * D;
    const float* scale_k_head = PER_TOKEN_SK
        ? (scale_K + bh_kv * S_kv_pad64)
        : (scale_K + bh_kv * (S_kv_pad64 / 64));
    const half* v_head = V_PADDED
        ? (V_fp16 + bh_kv * S_kv_pad64 * D)
        : (V_fp16 + static_cast<int64_t>(b) * stride_vb + static_cast<int64_t>(h_kv) * stride_vh);

    const int s8_row_in_pass = tid / S8_VECS_PER_ROW;
    const int s8_vec_in_row = tid % S8_VECS_PER_ROW;
    const int s8_col_bytes = s8_vec_in_row * 16;
    const int s8_col_b16 = s8_vec_in_row * 8;

    // Load Q_int8 [64, D] once into swizzled shared memory, then stage permanently in registers
    #pragma unroll
    for (int p = 0; p < S8_PASSES; ++p) {
        const int r = p * S8_ROWS_PER_PASS + s8_row_in_pass;
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(
            q_head_s8 + static_cast<int64_t>(q_start + r) * D + s8_col_bytes));
        *reinterpret_cast<uint4*>(smem_s8_b16 + swiz_b16_offset<D_B16>(r, s8_col_b16)) = qv;
    }
    __syncthreads();

    uint32_t q_frag[K_STEPS][2];
    #pragma unroll
    for (int kd = 0; kd < K_STEPS; ++kd) {
        ldmatrix_x2(q_frag[kd], smem_s8_b16 + swiz_b16_offset<D_B16>(warp_q + (lane & 15), kd * 8));
    }
    const float sq_log2e = __ldg(scale_q_head + q_block * 4 + warp_id) * sm_scale_log2e;
    __syncthreads();

    const int num_kv_tiles = (max_valid_k + Bc) / Bc;

    // Prime K_int8 tile 0 into swizzled shared memory
    #pragma unroll
    for (int p = 0; p < S8_PASSES; ++p) {
        const int r = p * S8_ROWS_PER_PASS + s8_row_in_pass;
        const uint4 kv0 = __ldg(reinterpret_cast<const uint4*>(
            k_head_s8 + static_cast<int64_t>(r) * D + s8_col_bytes));
        *reinterpret_cast<uint4*>(smem_s8_b16 + swiz_b16_offset<D_B16>(r, s8_col_b16)) = kv0;
    }
    if constexpr (PER_TOKEN_SK) {
        if (tid < Bc) {
            smem_sk[tid] = (tid < S_kv) ? __ldg(scale_k_head + tid) : 0.0f;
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

        // 1. Q_int8 @ K_int8^T on 2x-rate INT8 Tensor Cores (IMMA.8816.S8.S8 -> exact int32)
        uint32_t p_frag[N_BC][2];
        {
            int32_t s_lo[N_BC][2];
            int32_t s_hi[N_BC][2];

            #pragma unroll
            for (int kd = 0; kd < K_STEPS; ++kd) {
                #pragma unroll
                for (int ng = 0; ng < BC_GROUPS; ++ng) {
                    uint32_t k_frag[4];
                    ldmatrix_x4(k_frag, smem_s8_b16 + swiz_b16_offset<D_B16>(ng * 32 + lane, kd * 8));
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

            // 2. Per-tile / per-token FP32 dequant + base-2 Online Softmax -> FP16 P fragments
            const float tile_scale = PER_TOKEN_SK ? 0.0f : (sq_log2e * __ldg(scale_k_head + kt));
            const bool check_bounds = (CAUSAL && (kv_start + (Bc - 1) > (q_start + causal_q_offset))) || (kv_start + Bc > S_kv);

            float s_f32[N_BC][4];
            #pragma unroll
            for (int nb = 0; nb < N_BC; ++nb) {
                if constexpr (PER_TOKEN_SK) {
                    const int kc0 = nb * 8 + tid_in_grp * 2;
                    const float ts0 = sq_log2e * smem_sk[kc0];
                    const float ts1 = sq_log2e * smem_sk[kc0 + 1];
                    s_f32[nb][0] = __int2float_rn(s_lo[nb][0]) * ts0;
                    s_f32[nb][1] = __int2float_rn(s_lo[nb][1]) * ts1;
                    s_f32[nb][2] = __int2float_rn(s_hi[nb][0]) * ts0;
                    s_f32[nb][3] = __int2float_rn(s_hi[nb][1]) * ts1;
                } else {
                    s_f32[nb][0] = __int2float_rn(s_lo[nb][0]) * tile_scale;
                    s_f32[nb][1] = __int2float_rn(s_lo[nb][1]) * tile_scale;
                    s_f32[nb][2] = __int2float_rn(s_hi[nb][0]) * tile_scale;
                    s_f32[nb][3] = __int2float_rn(s_hi[nb][1]) * tile_scale;
                }

                if (check_bounds) {
                    const int gk0 = kv_start + nb * 8 + tid_in_grp * 2;
                    const int gk1 = gk0 + 1;
                    if (gk0 >= S_kv || (CAUSAL && gk0 > gq0_c)) s_f32[nb][0] = -INFINITY;
                    if (gk1 >= S_kv || (CAUSAL && gk1 > gq0_c)) s_f32[nb][1] = -INFINITY;
                    if (gk0 >= S_kv || (CAUSAL && gk0 > gq1_c)) s_f32[nb][2] = -INFINITY;
                    if (gk1 >= S_kv || (CAUSAL && gk1 > gq1_c)) s_f32[nb][3] = -INFINITY;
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

            const float neg_m0 = (m_row0 == -INFINITY) ? 0.0f : -m_row0;
            const float neg_m1 = (m_row1 == -INFINITY) ? 0.0f : -m_row1;

            float l_blk0 = 0.0f;
            float l_blk1 = 0.0f;
            #pragma unroll
            for (int nb = 0; nb < N_BC; ++nb) {
                const float p0 = fast_exp2f(s_f32[nb][0] + neg_m0);
                const float p1 = fast_exp2f(s_f32[nb][1] + neg_m0);
                const float p2 = fast_exp2f(s_f32[nb][2] + neg_m1);
                const float p3 = fast_exp2f(s_f32[nb][3] + neg_m1);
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
            l_row0 += l_blk0;
            l_row1 += l_blk1;
        }

        // 3. Load V_fp16 [64, D] into swizzled shared memory
        __syncthreads();
        load_v_fp16_tile_to_smem<D, V_PADDED>(v_head, stride_vs, kv_start, S_kv, smem_buf, aligned_v);
        __syncthreads();

        // 4. Prefetch K_int8[kt + 1] while accumulating O += P @ V on HMMA.1688.F32 + LDSM.trans
        uint4 next_k[S8_PASSES];
        float next_sk = 0.0f;
        if (kt + 1 < num_kv_tiles) {
            const int next_kv_start = (kt + 1) * Bc;
            #pragma unroll
            for (int p = 0; p < S8_PASSES; ++p) {
                const int r = p * S8_ROWS_PER_PASS + s8_row_in_pass;
                next_k[p] = __ldg(reinterpret_cast<const uint4*>(
                    k_head_s8 + static_cast<int64_t>(next_kv_start + r) * D + s8_col_bytes));
            }
            if constexpr (PER_TOKEN_SK) {
                if (tid < Bc) {
                    const int gk_next = next_kv_start + tid;
                    next_sk = (gk_next < S_kv) ? __ldg(scale_k_head + gk_next) : 0.0f;
                }
            }
        }

        #pragma unroll
        for (int nb = 0; nb < N_BC; ++nb) {
            #pragma unroll
            for (int dg = 0; dg < D_GROUPS; ++dg) {
                uint32_t v_frag[4];
                ldmatrix_x4_trans(v_frag, smem_buf + swiz_hd_offset<D>(nb * 8 + sub_k, dg * 32 + sub_m * 8));
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int nd = dg * 4 + ni;
                    mma_m16n8k8_f32(o_acc[nd], p_frag[nb][0], p_frag[nb][1], v_frag[ni], o_acc[nd]);
                }
            }
        }

        if (kt + 1 < num_kv_tiles) {
            __syncthreads();
            #pragma unroll
            for (int p = 0; p < S8_PASSES; ++p) {
                const int r = p * S8_ROWS_PER_PASS + s8_row_in_pass;
                *reinterpret_cast<uint4*>(smem_s8_b16 + swiz_b16_offset<D_B16>(r, s8_col_b16)) = next_k[p];
            }
            if constexpr (PER_TOKEN_SK) {
                if (tid < Bc) {
                    smem_sk[tid] = next_sk;
                }
            }
            __syncthreads();
        }
    }

    const float sv_head = V_PADDED ? __ldg(scale_V + bh_kv) : 1.0f;
    const float out_scale0 = (l_row0 > 0.0f) ? (sv_head / l_row0) : 0.0f;
    const float out_scale1 = (l_row1 > 0.0f) ? (sv_head / l_row1) : 0.0f;

    #pragma unroll
    for (int nd = 0; nd < D_TILES; ++nd) {
        const int out_c0 = nd * 8 + tid_in_grp * 2;
        if (gq0 < S_q) {
            store_attn_out_pair(
                O, out_t, o_head_off + static_cast<int64_t>(gq0) * D + out_c0,
                o_acc[nd][0] * out_scale0, o_acc[nd][1] * out_scale0);
        }
        if (gq1 < S_q) {
            store_attn_out_pair(
                O, out_t, o_head_off + static_cast<int64_t>(gq1) * D + out_c0,
                o_acc[nd][2] * out_scale1, o_acc[nd][3] * out_scale1);
        }
    }
}

// ============================================================================
// 5B. Full-IMMA SM 7.5 SageAttention-2 Forward Kernel (IMMA.8816.S8.S8 Q@K^T + P@V)
// ============================================================================
__device__ __forceinline__ uint32_t quant_p_u8_elem(float s_shifted) {
    // Fused FFMA round-to-nearest-even via 1.5 * 2^23 (avoids quarter-rate F2I unit on SM 7.5)
    float y = fmaf(fast_exp2f(s_shifted), 127.0f, 12582912.0f);
    int32_t q = static_cast<int32_t>(__float_as_uint(y) - 0x4B400000u);
    return static_cast<uint32_t>(max(0, min(127, q)));
}

__device__ __forceinline__ int sparge_first_active_kt(
    const uint32_t* __restrict__ mask_row,
    int num_kv_tiles,
    int num_k_words) {
    for (int w = 0; w < num_k_words; ++w) {
        const uint32_t bits = __ldg(mask_row + w);
        if (bits != 0u) {
            const int kt = (w << 5) + (__ffs(static_cast<int>(bits)) - 1);
            return (kt < num_kv_tiles) ? kt : -1;
        }
    }
    return -1;
}

__device__ __forceinline__ int sparge_next_active_kt(
    const uint32_t* __restrict__ mask_row,
    int cur_kt,
    int num_kv_tiles,
    int num_k_words) {
    const int next = cur_kt + 1;
    if (next >= num_kv_tiles) return -1;
    int w = next >> 5;
    const int bit = next & 31;
    uint32_t bits = __ldg(mask_row + w) & (~0u << bit);
    if (bits != 0u) {
        const int kt = (w << 5) + (__ffs(static_cast<int>(bits)) - 1);
        return (kt < num_kv_tiles) ? kt : -1;
    }
    for (++w; w < num_k_words; ++w) {
        bits = __ldg(mask_row + w);
        if (bits != 0u) {
            const int kt = (w << 5) + (__ffs(static_cast<int>(bits)) - 1);
            return (kt < num_kv_tiles) ? kt : -1;
        }
    }
    return -1;
}

template <int D, bool CAUSAL, bool SMOOTH_V, bool PER_ROW_P = true, bool SPARSE = false>
__global__ __launch_bounds__(128, (D == 128) ? 2 : 4) void sm75_sage_attn_imma_pv_kernel(
    const int8_t* __restrict__ Q_int8,
    const float* __restrict__ scale_Q,
    const int8_t* __restrict__ K_int8,
    const float* __restrict__ scale_K,
    const int8_t* __restrict__ V_int8_T,      // [B, H_kv, num_kv_tiles_alloc, D, 64]
    const float* __restrict__ scale_V_tile,   // [B, H_kv, num_kv_tiles_alloc]
    const float* __restrict__ scale_V_chan,   // [B, H_kv, D]
    const float* __restrict__ mean_V,         // [B, H_kv, D] (when SMOOTH_V)
    void* __restrict__ O,
    OutType out_t,
    int H_q, int H_kv, int gqa_ratio,
    int S_q, int S_kv, int S_q_pad64, int S_kv_pad64,
    int num_q_blocks, int group_q,
    float sm_scale_log2e,
    const uint32_t* __restrict__ block_mask_bits = nullptr,
    int num_k_words = 0) {

    constexpr int Br = 64;
    constexpr int Bc = 64;
    constexpr int THREADS = 128;
    constexpr int D_B16 = D / 2;
    constexpr int K_STEPS = D / 16;
    constexpr int BC_GROUPS = Bc / 32;
    constexpr int N_BC = Bc / 8;
    constexpr int KP_STEPS = Bc / 16;   // 4 IMMA k=16 steps across Bc=64
    constexpr int D_TILES = D / 8;
    constexpr int D_GROUPS = D / 32;

    constexpr int S8_VECS_PER_ROW = D / 16;
    constexpr int S8_ROWS_PER_PASS = THREADS / S8_VECS_PER_ROW;
    constexpr int S8_PASSES = Bc / S8_ROWS_PER_PASS;

    constexpr int V_VECS_PER_ROW = Bc / 16;  // 4 uint4s per 64-byte channel row
    constexpr int V_ROWS_PER_PASS = THREADS / V_VECS_PER_ROW;  // 32 channels per pass
    constexpr int V_PASSES = D / V_ROWS_PER_PASS;              // 4 (D=128) or 2 (D=64)

    // Dual swizzled INT8 shared memory buffers: 8 KiB + 8 KiB = 16 KiB (D=128), 4 + 4 = 8 KiB (D=64)
    __shared__ alignas(16) uint16_t smem_k_b16[Bc * D_B16];
    __shared__ alignas(16) uint16_t smem_v_b16[D * 32];

    int b = 0, h_q = 0, h_kv = 0, q_block = 0;
    if (!decode_sage_fwd_cta<CAUSAL>(gqa_ratio, num_q_blocks, group_q, b, h_q, h_kv, q_block)) {
        return;
    }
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
    const int max_valid_k = CAUSAL ? min(S_kv - 1, max_q_in_cta) : (S_kv - 1);

    if (max_valid_k < 0) {
        const int64_t o_head_off = (static_cast<int64_t>(b) * H_q + h_q) * S_q * D;
        #pragma unroll
        for (int nd = 0; nd < D_TILES; ++nd) {
            const int out_c0 = nd * 8 + tid_in_grp * 2;
            if (gq0 < S_q) {
                store_attn_out_pair(O, out_t, o_head_off + static_cast<int64_t>(gq0) * D + out_c0, 0.0f, 0.0f);
            }
            if (gq1 < S_q) {
                store_attn_out_pair(O, out_t, o_head_off + static_cast<int64_t>(gq1) * D + out_c0, 0.0f, 0.0f);
            }
        }
        return;
    }

    const int64_t bh_kv = static_cast<int64_t>(b) * H_kv + h_kv;
    const int num_kv_tiles_alloc = S_kv_pad64 / Bc;
    const int8_t* k_head_s8 = K_int8 + bh_kv * S_kv_pad64 * D;
    const float* scale_k_head = scale_K + bh_kv * num_kv_tiles_alloc;
    const int8_t* v_head_s8 = V_int8_T + bh_kv * static_cast<int64_t>(num_kv_tiles_alloc) * (D * Bc);
    const float* scale_v_tile_head = scale_V_tile + bh_kv * num_kv_tiles_alloc;

    const int s8_row_in_pass = tid / S8_VECS_PER_ROW;
    const int s8_vec_in_row = tid % S8_VECS_PER_ROW;
    const int s8_col_bytes = s8_vec_in_row * 16;
    const int s8_col_b16 = s8_vec_in_row * 8;

    const int v_row_in_pass = tid >> 2;
    const int v_vec_in_row = tid & 3;
    const int v_col_bytes = v_vec_in_row * 16;
    const int v_col_b16 = v_vec_in_row * 8;

    // 1. Load Q_int8 [64, D] once via smem_k_b16 and stage permanently in registers
    uint32_t q_frag[K_STEPS][2];
    float sq_log2e = 0.0f;
    {
        const int64_t bh_q = static_cast<int64_t>(b) * H_q + h_q;
        const int8_t* q_head_s8 = Q_int8 + bh_q * S_q_pad64 * D;
        const float* scale_q_head = scale_Q + bh_q * (S_q_pad64 / 16);
        #pragma unroll
        for (int p = 0; p < S8_PASSES; ++p) {
            const int r = p * S8_ROWS_PER_PASS + s8_row_in_pass;
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(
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

    const uint32_t* mask_row = nullptr;
    if constexpr (SPARSE) {
        const int64_t bh_q_mask = static_cast<int64_t>(b) * H_q + h_q;
        mask_row = block_mask_bits + (bh_q_mask * num_q_blocks + q_block) * num_k_words;
    }

    // 2. Prime first K_int8 and V_int8_T tile into dual swizzled shared memory buffers
    // For non-causal long sequences (num_kv_tiles > 256, > 6 MiB L2), alternate KV sweep direction
    // across 144-CTA waves (Boustrophedon / snake order) so wave N+1 starts on the tail tiles left hot in L2 by wave N!
    const bool rev_kv = (!SPARSE) && (!CAUSAL) && (num_kv_tiles > 256) && ((((q_block * gqa_ratio) + (h_q % gqa_ratio)) / 144) & 1);
    int cur_kt = 0;
    if constexpr (SPARSE) {
        cur_kt = sparge_first_active_kt(mask_row, num_kv_tiles, num_k_words);
        if (cur_kt < 0) {
            const int64_t o_head_off = (static_cast<int64_t>(b) * H_q + h_q) * S_q * D;
            #pragma unroll
            for (int nd = 0; nd < D_TILES; ++nd) {
                const int out_c0 = nd * 8 + tid_in_grp * 2;
                if (gq0 < S_q) {
                    store_attn_out_pair(O, out_t, o_head_off + static_cast<int64_t>(gq0) * D + out_c0, 0.0f, 0.0f);
                }
                if (gq1 < S_q) {
                    store_attn_out_pair(O, out_t, o_head_off + static_cast<int64_t>(gq1) * D + out_c0, 0.0f, 0.0f);
                }
            }
            return;
        }
    } else {
        cur_kt = rev_kv ? (num_kv_tiles - 1) : 0;
    }
    {
        const int first_kv_start = cur_kt * Bc;
        #pragma unroll
        for (int p = 0; p < S8_PASSES; ++p) {
            const int r = p * S8_ROWS_PER_PASS + s8_row_in_pass;
            const uint4 kv0 = __ldg(reinterpret_cast<const uint4*>(
                k_head_s8 + static_cast<int64_t>(first_kv_start + r) * D + s8_col_bytes));
            *reinterpret_cast<uint4*>(smem_k_b16 + swiz_b16_offset<D_B16>(r, s8_col_b16)) = kv0;
        }
        const int8_t* v_tile0 = v_head_s8 + static_cast<int64_t>(cur_kt) * (D * Bc);
        #pragma unroll
        for (int p = 0; p < V_PASSES; ++p) {
            const int d_r = p * V_ROWS_PER_PASS + v_row_in_pass;
            const uint4 vv0 = __ldg(reinterpret_cast<const uint4*>(
                v_tile0 + d_r * Bc + v_col_bytes));
            *reinterpret_cast<uint4*>(smem_v_b16 + swiz_b16_offset<32>(d_r, v_col_b16)) = vv0;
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

    int kt_step = 0;
    while (true) {
        const int kt = SPARSE ? cur_kt : (rev_kv ? (num_kv_tiles - 1 - kt_step) : kt_step);
        const int kv_start = kt * Bc;

        // Phase A: Q_int8 @ K_int8^T on 2x-rate IMMA.8816.S8.S8 + Online Softmax + P_int8 Pack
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

            // Mask low 2 mantissa bits of tile_scale (<2.4e-7 rel) so 12582912.0f * ts_exact (3 * 2^22 * ts_exact)
            // is 100% rounding-free in 24-bit FP32, fusing I2F + FMUL into a single exact FFMA!
            const float raw_ts = sq_log2e * __ldg(scale_k_head + kt);
            const float ts_exact = __uint_as_float(__float_as_uint(raw_ts) & ~3u);
            const float qk_bias = -12582912.0f * ts_exact;
            const bool check_bounds = (CAUSAL && (kv_start + (Bc - 1) > q_start)) || (kv_start + Bc > S_kv);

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
                    if (gk0 >= S_kv || (CAUSAL && gk0 > gq0)) s_f32[nb][0] = -INFINITY;
                    if (gk1 >= S_kv || (CAUSAL && gk1 > gq0)) s_f32[nb][1] = -INFINITY;
                    if (gk0 >= S_kv || (CAUSAL && gk0 > gq1)) s_f32[nb][2] = -INFINITY;
                    if (gk1 >= S_kv || (CAUSAL && gk1 > gq1)) s_f32[nb][3] = -INFINITY;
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

            float neg_ref0 = 0.0f;
            float neg_ref1 = 0.0f;
            if constexpr (PER_ROW_P) {
                neg_ref0 = (m_blk0 == -INFINITY) ? 0.0f : -m_blk0;
                neg_ref1 = (m_blk1 == -INFINITY) ? 0.0f : -m_blk1;
                beta0 = (m_blk0 == -INFINITY || m_row0 == -INFINITY)
                    ? 0.0f
                    : (fast_exp2f(m_blk0 - m_row0) * (1.0f / 127.0f));
                beta1 = (m_blk1 == -INFINITY || m_row1 == -INFINITY)
                    ? 0.0f
                    : (fast_exp2f(m_blk1 - m_row1) * (1.0f / 127.0f));
            } else {
                neg_ref0 = (m_row0 == -INFINITY) ? 0.0f : -m_row0;
                neg_ref1 = (m_row1 == -INFINITY) ? 0.0f : -m_row1;
                beta0 = (m_blk0 == -INFINITY || m_row0 == -INFINITY) ? 0.0f : (1.0f / 127.0f);
                beta1 = (m_blk1 == -INFINITY || m_row1 == -INFINITY) ? 0.0f : (1.0f / 127.0f);
            }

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

        // Phase B: Software-prefetch next tile(s) behind IMMA.8816 P @ V!
        // At D=128 (2 CTAs/SM, 255-reg ceiling), prefetch BOTH K[kt+1] and V[kt+1] in registers;
        // at D=64 (4 CTAs/SM = 50% warp occupancy, 128-reg ceiling), prefetch K[kt+1] in registers
        // and stream V[kt+1] at commit to stay strictly <= 128 regs with 0 spills.
        uint4 next_k[S8_PASSES];
        uint4 next_v[(D == 128) ? V_PASSES : 1];
        int next_kt = -1;
        bool has_next_kt = false;
        if constexpr (SPARSE) {
            next_kt = sparge_next_active_kt(mask_row, kt, num_kv_tiles, num_k_words);
            has_next_kt = (next_kt >= 0);
        } else {
            has_next_kt = (kt_step + 1 < num_kv_tiles);
            next_kt = rev_kv ? (kt - 1) : (kt + 1);
        }
        if (has_next_kt) {
            const int next_kv_start = next_kt * Bc;
            #pragma unroll
            for (int p = 0; p < S8_PASSES; ++p) {
                const int r = p * S8_ROWS_PER_PASS + s8_row_in_pass;
                next_k[p] = __ldg(reinterpret_cast<const uint4*>(
                    k_head_s8 + static_cast<int64_t>(next_kv_start + r) * D + s8_col_bytes));
            }
            if constexpr (D == 128) {
                const int8_t* v_tile_next = v_head_s8 + static_cast<int64_t>(next_kt) * (D * Bc);
                #pragma unroll
                for (int p = 0; p < V_PASSES; ++p) {
                    const int d_r = p * V_ROWS_PER_PASS + v_row_in_pass;
                    next_v[p] = __ldg(reinterpret_cast<const uint4*>(
                        v_tile_next + d_r * Bc + v_col_bytes));
                }
            }
        }

        // Accumulate P_int8 [16, 64] @ V_int8_T^T [64, D] directly on 2x-rate IMMA.8816.S8.S8!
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
            for (int p = 0; p < S8_PASSES; ++p) {
                const int r = p * S8_ROWS_PER_PASS + s8_row_in_pass;
                *reinterpret_cast<uint4*>(smem_k_b16 + swiz_b16_offset<D_B16>(r, s8_col_b16)) = next_k[p];
            }
            if constexpr (D == 128) {
                #pragma unroll
                for (int p = 0; p < V_PASSES; ++p) {
                    const int d_r = p * V_ROWS_PER_PASS + v_row_in_pass;
                    *reinterpret_cast<uint4*>(smem_v_b16 + swiz_b16_offset<32>(d_r, v_col_b16)) = next_v[p];
                }
            } else {
                const int8_t* v_tile_next = v_head_s8 + static_cast<int64_t>(next_kt) * (D * Bc);
                #pragma unroll
                for (int p = 0; p < V_PASSES; ++p) {
                    const int d_r = p * V_ROWS_PER_PASS + v_row_in_pass;
                    const uint4 vv = __ldg(reinterpret_cast<const uint4*>(
                        v_tile_next + d_r * Bc + v_col_bytes));
                    *reinterpret_cast<uint4*>(smem_v_b16 + swiz_b16_offset<32>(d_r, v_col_b16)) = vv;
                }
            }
            __syncthreads();
            if constexpr (SPARSE) {
                cur_kt = next_kt;
            } else {
                ++kt_step;
            }
        } else {
            break;
        }
    }

    const int64_t o_head_off = (static_cast<int64_t>(b) * H_q + h_q) * S_q * D;
    const bool valid_l0 = (l_row0 > 0.0f);
    const bool valid_l1 = (l_row1 > 0.0f);
    const float inv_l0 = valid_l0 ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = valid_l1 ? (1.0f / l_row1) : 0.0f;
    const float* w_v_head = scale_V_chan + bh_kv * D;
    const float* c_v_head = SMOOTH_V ? (mean_V + bh_kv * D) : nullptr;

    #pragma unroll
    for (int nd = 0; nd < D_TILES; ++nd) {
        const int out_c0 = nd * 8 + tid_in_grp * 2;
        const float2 wv = __ldg(reinterpret_cast<const float2*>(w_v_head + out_c0));
        float2 cv = make_float2(0.0f, 0.0f);
        if constexpr (SMOOTH_V) {
            cv = __ldg(reinterpret_cast<const float2*>(c_v_head + out_c0));
        }
        if (gq0 < S_q) {
            const float bias0 = valid_l0 ? cv.x : 0.0f;
            const float bias1 = valid_l0 ? cv.y : 0.0f;
            store_attn_out_pair(
                O, out_t, o_head_off + static_cast<int64_t>(gq0) * D + out_c0,
                fmaf(o_acc[nd][0], inv_l0 * wv.x, bias0),
                fmaf(o_acc[nd][1], inv_l0 * wv.y, bias1));
        }
        if (gq1 < S_q) {
            const float bias0 = valid_l1 ? cv.x : 0.0f;
            const float bias1 = valid_l1 ? cv.y : 0.0f;
            store_attn_out_pair(
                O, out_t, o_head_off + static_cast<int64_t>(gq1) * D + out_c0,
                fmaf(o_acc[nd][2], inv_l1 * wv.x, bias0),
                fmaf(o_acc[nd][3], inv_l1 * wv.y, bias1));
        }
    }
}

// ============================================================================
// 6. GQA-Grouped Split-KV Decode Kernel + Online-Softmax LSE Combine Kernel
// ============================================================================
// Packs up to 16 (s_q, gqa_idx) query vectors sharing a single (b, h_kv) KV head
// into one M=16 Tensor Core tile, quantizes Q per-row inline in shared memory,
// splits each Bc=64 KV tile 4x16 across the 4 warps in the CTA, and splits the
// KV sequence across `num_splits` CTAs to saturate all 72 Turing SMs at M=1..8
// while reading K_int8 and V_fp16 from DRAM only ONCE across GQA heads!

template <int D, bool Q_BF16, bool CAUSAL>
__global__ __launch_bounds__(128) void sm75_sage_splitkv_decode_kernel(
    const uint16_t* __restrict__ Q,
    const int8_t* __restrict__ K_int8,
    const float* __restrict__ scale_K,
    const half* __restrict__ V_fp16,
    const float* __restrict__ scale_V,
    void* __restrict__ O,
    float* __restrict__ O_partial,
    float* __restrict__ LSE_partial,
    OutType out_t,
    int64_t stride_qb, int64_t stride_qh, int64_t stride_qs,
    int H_q, int H_kv, int gqa_ratio,
    int S_q, int S_kv, int max_seq_pad64,
    int num_q_tiles, int num_splits, int causal_q_offset,
    float sm_scale_log2e, bool aligned_q) {

    constexpr int Bc = 64;
    constexpr int BC_WARP = 16;
    constexpr int N_BC_WARP = BC_WARP / 8;  // 2
    constexpr int THREADS = 128;
    constexpr int D_B16 = D / 2;
    constexpr int K_STEPS = D / 16;
    constexpr int D_TILES = D / 8;
    constexpr int D_GROUPS = D / 32;

    constexpr int S8_VECS_PER_ROW = D / 16;
    constexpr int S8_ROWS_PER_PASS = THREADS / S8_VECS_PER_ROW;
    constexpr int S8_PASSES = Bc / S8_ROWS_PER_PASS;

    __shared__ alignas(16) half smem_buf[Bc * D];
    __shared__ float smem_sk[Bc];
    __shared__ float smem_sq[16];
    __shared__ float smem_ml[4][16][2];
    __shared__ float smem_row_m[16];
    __shared__ float smem_row_inv_l_sv[16];

    uint16_t* const smem_s8_b16 = reinterpret_cast<uint16_t*>(smem_buf);

    const int linear_x = blockIdx.x;
    const int q_tile = linear_x % num_q_tiles;
    const int bh_kv = linear_x / num_q_tiles;
    const int b = bh_kv / H_kv;
    const int h_kv = bh_kv % H_kv;
    const int split_id = blockIdx.y;

    const int q_tile_start = q_tile * 16;
    const int total_q_vecs = S_q * gqa_ratio;

    const int max_q_local = min(q_tile_start + 15, total_q_vecs - 1);
    const int max_qs = max_q_local / gqa_ratio;
    const int max_valid_k = CAUSAL ? min(S_kv - 1, causal_q_offset + max_qs) : (S_kv - 1);
    const int total_kv_tiles = (max_valid_k >= 0) ? ((max_valid_k + Bc) / Bc) : 0;

    const int tiles_per_split = (total_kv_tiles + num_splits - 1) / num_splits;
    const int kt_start = split_id * tiles_per_split;
    const int kt_end = min(total_kv_tiles, kt_start + tiles_per_split);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int sub_m = lane >> 3;
    const int sub_k = lane & 7;

    const int B_dim = gridDim.x / (H_kv * num_q_tiles);
    if (kt_start >= kt_end) {
        if (num_splits == 1) {
            constexpr int PAIRS_PER_ROW = D / 2;
            for (int idx = tid; idx < 16 * PAIRS_PER_ROW; idx += THREADS) {
                const int r = idx / PAIRS_PER_ROW;
                const int col0 = (idx % PAIRS_PER_ROW) * 2;
                const int q_local = q_tile_start + r;
                if (q_local < total_q_vecs) {
                    const int qs = q_local / gqa_ratio;
                    const int h_q = h_kv * gqa_ratio + (q_local % gqa_ratio);
                    const int64_t off = ((static_cast<int64_t>(b) * H_q + h_q) * S_q + qs) * D + col0;
                    store_attn_out_pair(O, out_t, off, 0.0f, 0.0f);
                }
            }
        } else if (tid < 16) {
            const int q_local = q_tile_start + tid;
            if (q_local < total_q_vecs) {
                const int qs = q_local / gqa_ratio;
                const int h_q = h_kv * gqa_ratio + (q_local % gqa_ratio);
                const int64_t lse_idx = ((static_cast<int64_t>(split_id) * B_dim + b) * H_q + h_q) * S_q + qs;
                LSE_partial[lse_idx] = -INFINITY;
            }
        }
        return;
    }

    // 1. Inline per-row symmetric INT8 quantization of up to 16 Q rows into swizzled smem
    {
        const int r_load = tid >> 3;   // 0..15
        const int lane8 = tid & 7;     // 0..7
        const int q_local = q_tile_start + r_load;
        const bool valid_q = (q_local < total_q_vecs);

        if constexpr (D == 64) {
            float vf[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float amax = 0.0f;
            if (valid_q) {
                const int qs = q_local / gqa_ratio;
                const int h_q = h_kv * gqa_ratio + (q_local % gqa_ratio);
                const int col = lane8 * 8;
                const uint16_t* q_ptr = Q + static_cast<int64_t>(b) * stride_qb +
                                        static_cast<int64_t>(h_q) * stride_qh +
                                        static_cast<int64_t>(qs) * stride_qs + col;
                RawVec8U16 raw = load_strided_vec8_u16(q_ptr, aligned_q);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float val = bits16_to_f32<Q_BF16>(raw.u[i]);
                    vf[i] = val;
                    amax = fmaxf(amax, fabsf(val));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            if (lane8 == 0) {
                smem_sq[r_load] = valid_q ? ((amax * (1.0f / 127.0f)) * sm_scale_log2e) : 0.0f;
            }
            const float inv_s = valid_q ? compute_s8_inv_scale(amax) : 0.0f;
            const float eff_amax = valid_q ? amax : 0.0f;
            uint2 packed = pack_f32x8_to_s8x8(vf, eff_amax, inv_s);
            *reinterpret_cast<uint2*>(smem_s8_b16 + swiz_b16_offset<D_B16>(r_load, lane8 * 4)) = packed;
        } else {
            float vf0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float vf1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float amax = 0.0f;
            if (valid_q) {
                const int qs = q_local / gqa_ratio;
                const int h_q = h_kv * gqa_ratio + (q_local % gqa_ratio);
                const int col = lane8 * 16;
                const uint16_t* q_ptr = Q + static_cast<int64_t>(b) * stride_qb +
                                        static_cast<int64_t>(h_q) * stride_qh +
                                        static_cast<int64_t>(qs) * stride_qs + col;
                RawVec8U16 raw0 = load_strided_vec8_u16(q_ptr, aligned_q);
                RawVec8U16 raw1 = load_strided_vec8_u16(q_ptr + 8, aligned_q);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float v0 = bits16_to_f32<Q_BF16>(raw0.u[i]);
                    float v1 = bits16_to_f32<Q_BF16>(raw1.u[i]);
                    vf0[i] = v0;
                    vf1[i] = v1;
                    amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            if (lane8 == 0) {
                smem_sq[r_load] = valid_q ? ((amax * (1.0f / 127.0f)) * sm_scale_log2e) : 0.0f;
            }
            const float inv_s = valid_q ? compute_s8_inv_scale(amax) : 0.0f;
            const float eff_amax = valid_q ? amax : 0.0f;
            uint2 p0 = pack_f32x8_to_s8x8(vf0, eff_amax, inv_s);
            uint2 p1 = pack_f32x8_to_s8x8(vf1, eff_amax, inv_s);
            *reinterpret_cast<uint4*>(smem_s8_b16 + swiz_b16_offset<D_B16>(r_load, lane8 * 8)) =
                make_uint4(p0.x, p0.y, p1.x, p1.y);
        }
    }
    __syncthreads();

    const int qr0 = group_id;      // 0..7
    const int qr1 = group_id + 8;  // 8..15
    uint32_t q_frag[K_STEPS][2];
    #pragma unroll
    for (int kd = 0; kd < K_STEPS; ++kd) {
        ldmatrix_x2(q_frag[kd], smem_s8_b16 + swiz_b16_offset<D_B16>(lane & 15, kd * 8));
    }
    const float sq0 = smem_sq[qr0];
    const float sq1 = smem_sq[qr1];
    const int gq0_c = causal_q_offset + ((q_tile_start + qr0) / gqa_ratio);
    const int gq1_c = causal_q_offset + ((q_tile_start + qr1) / gqa_ratio);
    const int min_gq_c = causal_q_offset + (q_tile_start / gqa_ratio);
    __syncthreads();

    const int8_t* k_head_s8 = K_int8 + static_cast<int64_t>(bh_kv) * max_seq_pad64 * D;
    const float* scale_k_head = scale_K + static_cast<int64_t>(bh_kv) * max_seq_pad64;
    const half* v_head = V_fp16 + static_cast<int64_t>(bh_kv) * max_seq_pad64 * D;

    const int s8_row_in_pass = tid / S8_VECS_PER_ROW;
    const int s8_vec_in_row = tid % S8_VECS_PER_ROW;
    const int s8_col_bytes = s8_vec_in_row * 16;
    const int s8_col_b16 = s8_vec_in_row * 8;

    // Prime first K_int8 + scale_K tile for this split
    {
        const int kv0_start = kt_start * Bc;
        #pragma unroll
        for (int p = 0; p < S8_PASSES; ++p) {
            const int r = p * S8_ROWS_PER_PASS + s8_row_in_pass;
            const uint4 kv0 = __ldg(reinterpret_cast<const uint4*>(
                k_head_s8 + static_cast<int64_t>(kv0_start + r) * D + s8_col_bytes));
            *reinterpret_cast<uint4*>(smem_s8_b16 + swiz_b16_offset<D_B16>(r, s8_col_b16)) = kv0;
        }
        if (tid < Bc) {
            const int gk = kv0_start + tid;
            smem_sk[tid] = (gk < S_kv) ? __ldg(scale_k_head + gk) : 0.0f;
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

            const bool check_bounds =
                (CAUSAL && (warp_kv_base + (BC_WARP - 1) > min_gq_c)) ||
                (warp_kv_base + BC_WARP > S_kv);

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
                    const int gk1 = gk0 + 1;
                    if (gk0 >= S_kv || (CAUSAL && gk0 > gq0_c)) s_f32[nb][0] = -INFINITY;
                    if (gk1 >= S_kv || (CAUSAL && gk1 > gq0_c)) s_f32[nb][1] = -INFINITY;
                    if (gk0 >= S_kv || (CAUSAL && gk0 > gq1_c)) s_f32[nb][2] = -INFINITY;
                    if (gk1 >= S_kv || (CAUSAL && gk1 > gq1_c)) s_f32[nb][3] = -INFINITY;
                }
            }

            float m_blk0 = -INFINITY;
            float m_blk1 = -INFINITY;
            #pragma unroll
            for (int nb = 0; nb < N_BC_WARP; ++nb) {
                m_blk0 = fmaxf(m_blk0, fmaxf(s_f32[nb][0], s_f32[nb][1]));
                m_blk1 = fmaxf(m_blk1, fmaxf(s_f32[nb][2], s_f32[nb][3]));
            }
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

        // Load V_fp16 [64, D] into swizzled shared memory
        __syncthreads();
        load_v_fp16_tile_to_smem<D, true>(v_head, D, kv_start, S_kv, smem_buf, true);
        __syncthreads();

        // Prefetch next K_int8 + scale_K behind HMMA.1688.F32
        uint4 next_k[S8_PASSES];
        float next_sk = 0.0f;
        if (kt + 1 < kt_end) {
            const int next_kv_start = (kt + 1) * Bc;
            #pragma unroll
            for (int p = 0; p < S8_PASSES; ++p) {
                const int r = p * S8_ROWS_PER_PASS + s8_row_in_pass;
                next_k[p] = __ldg(reinterpret_cast<const uint4*>(
                    k_head_s8 + static_cast<int64_t>(next_kv_start + r) * D + s8_col_bytes));
            }
            if (tid < Bc) {
                const int gk_next = next_kv_start + tid;
                next_sk = (gk_next < S_kv) ? __ldg(scale_k_head + gk_next) : 0.0f;
            }
        }

        #pragma unroll
        for (int nb = 0; nb < N_BC_WARP; ++nb) {
            #pragma unroll
            for (int dg = 0; dg < D_GROUPS; ++dg) {
                uint32_t v_frag[4];
                ldmatrix_x4_trans(
                    v_frag,
                    smem_buf + swiz_hd_offset<D>(warp_kv_off + nb * 8 + sub_k, dg * 32 + sub_m * 8));
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int nd = dg * 4 + ni;
                    mma_m16n8k8_f32(o_acc[nd], p_frag[nb][0], p_frag[nb][1], v_frag[ni], o_acc[nd]);
                }
            }
        }

        if (kt + 1 < kt_end) {
            __syncthreads();
            #pragma unroll
            for (int p = 0; p < S8_PASSES; ++p) {
                const int r = p * S8_ROWS_PER_PASS + s8_row_in_pass;
                *reinterpret_cast<uint4*>(smem_s8_b16 + swiz_b16_offset<D_B16>(r, s8_col_b16)) = next_k[p];
            }
            if (tid < Bc) {
                smem_sk[tid] = next_sk;
            }
            __syncthreads();
        }
    }

    // Intra-CTA cross-warp online-softmax reduction across the 4 warps
    if (tid_in_grp == 0) {
        smem_ml[warp_id][qr0][0] = m_row0;
        smem_ml[warp_id][qr0][1] = l_row0;
        smem_ml[warp_id][qr1][0] = m_row1;
        smem_ml[warp_id][qr1][1] = l_row1;
    }
    __syncthreads();

    const float sv_head = __ldg(scale_V + bh_kv);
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
        smem_row_inv_l_sv[r] = (l_c > 0.0f) ? (sv_head / l_c) : 0.0f;

        if (num_splits > 1) {
            const int q_local = q_tile_start + r;
            if (q_local < total_q_vecs) {
                const int qs = q_local / gqa_ratio;
                const int h_q = h_kv * gqa_ratio + (q_local % gqa_ratio);
                const int64_t lse_idx = ((static_cast<int64_t>(split_id) * B_dim + b) * H_q + h_q) * S_q + qs;
                LSE_partial[lse_idx] = (l_c > 0.0f && m_c != -INFINITY) ? (m_c + log2f(l_c)) : -INFINITY;
            }
        }
    }
    __syncthreads();

    const float m_c0 = smem_row_m[qr0];
    const float m_c1 = smem_row_m[qr1];
    const float w0 = (m_row0 != -INFINITY && m_c0 != -INFINITY)
        ? (exp2f(m_row0 - m_c0) * smem_row_inv_l_sv[qr0])
        : 0.0f;
    const float w1 = (m_row1 != -INFINITY && m_c1 != -INFINITY)
        ? (exp2f(m_row1 - m_c1) * smem_row_inv_l_sv[qr1])
        : 0.0f;

    float* const smem_red = reinterpret_cast<float*>(smem_buf);
    constexpr int HALF_D = D / 2;
    constexpr int HALF_TILES = D_TILES / 2;
    constexpr int PAIRS_PER_HALF = HALF_D / 2;
    constexpr int TOTAL_HALF_PAIRS = 16 * PAIRS_PER_HALF;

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
            const int q_local = q_tile_start + r;
            if (q_local < total_q_vecs) {
                const float2 s0 = *reinterpret_cast<const float2*>(smem_red + (0 * 16 + r) * HALF_D + c_local);
                const float2 s1 = *reinterpret_cast<const float2*>(smem_red + (1 * 16 + r) * HALF_D + c_local);
                const float2 s2 = *reinterpret_cast<const float2*>(smem_red + (2 * 16 + r) * HALF_D + c_local);
                const float2 s3 = *reinterpret_cast<const float2*>(smem_red + (3 * 16 + r) * HALF_D + c_local);
                const float v0 = (s0.x + s1.x) + (s2.x + s3.x);
                const float v1 = (s0.y + s1.y) + (s2.y + s3.y);
                const int qs = q_local / gqa_ratio;
                const int h_q = h_kv * gqa_ratio + (q_local % gqa_ratio);
                const int out_col = hd * HALF_D + c_local;
                if (num_splits == 1) {
                    const int64_t off = ((static_cast<int64_t>(b) * H_q + h_q) * S_q + qs) * D + out_col;
                    store_attn_out_pair(O, out_t, off, v0, v1);
                } else {
                    const int64_t off =
                        (((static_cast<int64_t>(split_id) * B_dim + b) * H_q + h_q) * S_q + qs) * D + out_col;
                    *reinterpret_cast<float2*>(O_partial + off) = make_float2(v0, v1);
                }
            }
        }
    }
}

template <int D>
__global__ __launch_bounds__((D == 128) ? 64 : 32) void sm75_sage_splitkv_combine_kernel(
    const float* __restrict__ O_partial,
    const float* __restrict__ LSE_partial,
    void* __restrict__ O,
    OutType out_t,
    int64_t total_q_rows,
    int num_splits) {

    constexpr int THREADS = D / 2;
    __shared__ float smem_w[32];
    __shared__ float smem_inv_sum;

    const int64_t row_idx = blockIdx.x;
    if (row_idx >= total_q_rows) {
        return;
    }
    const int tid = threadIdx.x;
    const int col0 = tid * 2;

    if (tid < 32) {
        float lse = (tid < num_splits)
            ? __ldg(LSE_partial + static_cast<int64_t>(tid) * total_q_rows + row_idx)
            : -INFINITY;
        float lse_max = lse;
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
            smem_inv_sum = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
        }
    }
    if constexpr (THREADS > 32) {
        __syncthreads();
    } else {
        __syncwarp();
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const float inv_sum = smem_inv_sum;
    if (inv_sum > 0.0f) {
        for (int s = 0; s < num_splits; ++s) {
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
    store_attn_out_pair(O, out_t, row_idx * D + col0, acc0, acc1);
}

void check_sm75_device() {
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5),
                "carbons_kernels.sage_sm75 requires SM 7.5 (Turing) or newer");
}

bool is_aligned_bhsd_u16(const uint16_t* ptr, int64_t sb, int64_t sh, int64_t ss) {
    return ((reinterpret_cast<uintptr_t>(ptr) % 16u) == 0u) &&
           ((sb % 8) == 0) && ((sh % 8) == 0) && ((ss % 8) == 0);
}

int choose_seq_splits(int bh, int seq_len) {
    if (seq_len <= 128) {
        return 1;
    }
    const int max_by_seq = (seq_len + 63) / 64;
    const int target_splits = std::max(1, 288 / std::max(1, bh));
    return std::min(32, std::min(max_by_seq, target_splits));
}

int choose_decode_kv_splits(int head_dim, int64_t base_ctas, int total_kv_tiles, int64_t num_splits_override) {
    if (total_kv_tiles <= 1) {
        return 1;
    }
    if (num_splits_override >= 1) {
        int req = static_cast<int>(std::min<int64_t>(32, num_splits_override));
        int tiles_per = (total_kv_tiles + req - 1) / req;
        return (total_kv_tiles + tiles_per - 1) / tiles_per;
    }
    // At D=128, 64 CTAs (M=8, H_kv=8) already reaches ~88% of peak GDDR6 bandwidth in 1 wave without combine overhead
    if (head_dim == 128 && base_ctas >= 64) {
        return 1;
    }
    const int target_ctas = (head_dim == 128) ? 144 : 216;
    if (base_ctas >= target_ctas) {
        return 1;
    }
    const int min_tiles_per_split = (base_ctas <= 16 && total_kv_tiles < 32) ? 1 : 2;
    const int max_by_tiles = std::max(1, total_kv_tiles / min_tiles_per_split);
    const int target_raw = static_cast<int>((target_ctas + base_ctas - 1) / std::max<int64_t>(1, base_ctas));
    const int raw_splits = std::min(32, std::min(max_by_tiles, std::max(1, target_raw)));
    const int tiles_per_split = (total_kv_tiles + raw_splits - 1) / raw_splits;
    return (total_kv_tiles + tiles_per_split - 1) / tiles_per_split;
}

void compute_k_mean_into(
    const torch::Tensor& k,
    torch::Tensor& mean_k,
    cudaStream_t stream) {
    const int B = static_cast<int>(k.size(0));
    const int H_kv = static_cast<int>(k.size(1));
    const int S_kv = static_cast<int>(k.size(2));
    const int D = static_cast<int>(k.size(3));
    const int BH_kv = B * H_kv;
    const uint16_t* k_ptr = static_cast<const uint16_t*>(k.data_ptr());
    const bool aligned_k = is_aligned_bhsd_u16(k_ptr, k.stride(0), k.stride(1), k.stride(2));
    const bool is_bf16 = (k.scalar_type() == at::kBFloat16);

    const int splits = choose_seq_splits(BH_kv, S_kv);
    const float inv_s_kv = 1.0f / static_cast<float>(S_kv);
    if (splits == 1) {
        dim3 grid_m(BH_kv, 1);
        if (D == 64) {
            if (is_bf16) {
                sage_k_channel_mean_partial_kernel<64, true><<<grid_m, 256, 0, stream>>>(
                    k_ptr, mean_k.data_ptr<float>(), k.stride(0), k.stride(1), k.stride(2),
                    H_kv, S_kv, 1, inv_s_kv, aligned_k);
            } else {
                sage_k_channel_mean_partial_kernel<64, false><<<grid_m, 256, 0, stream>>>(
                    k_ptr, mean_k.data_ptr<float>(), k.stride(0), k.stride(1), k.stride(2),
                    H_kv, S_kv, 1, inv_s_kv, aligned_k);
            }
        } else {
            if (is_bf16) {
                sage_k_channel_mean_partial_kernel<128, true><<<grid_m, 256, 0, stream>>>(
                    k_ptr, mean_k.data_ptr<float>(), k.stride(0), k.stride(1), k.stride(2),
                    H_kv, S_kv, 1, inv_s_kv, aligned_k);
            } else {
                sage_k_channel_mean_partial_kernel<128, false><<<grid_m, 256, 0, stream>>>(
                    k_ptr, mean_k.data_ptr<float>(), k.stride(0), k.stride(1), k.stride(2),
                    H_kv, S_kv, 1, inv_s_kv, aligned_k);
            }
        }
    } else {
        auto partial = torch::empty({BH_kv, splits, D}, k.options().dtype(at::kFloat));
        dim3 grid_m(BH_kv, splits);
        if (D == 64) {
            if (is_bf16) {
                sage_k_channel_mean_partial_kernel<64, true><<<grid_m, 256, 0, stream>>>(
                    k_ptr, partial.data_ptr<float>(), k.stride(0), k.stride(1), k.stride(2),
                    H_kv, S_kv, splits, 1.0f, aligned_k);
            } else {
                sage_k_channel_mean_partial_kernel<64, false><<<grid_m, 256, 0, stream>>>(
                    k_ptr, partial.data_ptr<float>(), k.stride(0), k.stride(1), k.stride(2),
                    H_kv, S_kv, splits, 1.0f, aligned_k);
            }
            sage_k_channel_mean_reduce_kernel<64><<<BH_kv, 64, 0, stream>>>(
                partial.data_ptr<float>(), mean_k.data_ptr<float>(), splits, inv_s_kv);
        } else {
            if (is_bf16) {
                sage_k_channel_mean_partial_kernel<128, true><<<grid_m, 256, 0, stream>>>(
                    k_ptr, partial.data_ptr<float>(), k.stride(0), k.stride(1), k.stride(2),
                    H_kv, S_kv, splits, 1.0f, aligned_k);
            } else {
                sage_k_channel_mean_partial_kernel<128, false><<<grid_m, 256, 0, stream>>>(
                    k_ptr, partial.data_ptr<float>(), k.stride(0), k.stride(1), k.stride(2),
                    H_kv, S_kv, splits, 1.0f, aligned_k);
            }
            sage_k_channel_mean_reduce_kernel<128><<<BH_kv, 128, 0, stream>>>(
                partial.data_ptr<float>(), mean_k.data_ptr<float>(), splits, inv_s_kv);
        }
    }
}

std::tuple<torch::Tensor, torch::Tensor> quant_q_impl(
    const torch::Tensor& q, cudaStream_t stream) {
    const int B = static_cast<int>(q.size(0));
    const int H_q = static_cast<int>(q.size(1));
    const int S_q = static_cast<int>(q.size(2));
    const int D = static_cast<int>(q.size(3));
    const int S_q_pad64 = ((S_q + 63) / 64) * 64;
    const int num_q16_blocks = S_q_pad64 / 16;

    auto q_int8 = torch::empty({B, H_q, S_q_pad64, D}, q.options().dtype(at::kChar));
    auto scale_q = torch::empty({B, H_q, num_q16_blocks}, q.options().dtype(at::kFloat));

    const uint16_t* q_ptr = static_cast<const uint16_t*>(q.data_ptr());
    const bool aligned_q = is_aligned_bhsd_u16(q_ptr, q.stride(0), q.stride(1), q.stride(2));
    const int total_blks = B * H_q * num_q16_blocks;
    const bool is_bf16 = (q.scalar_type() == at::kBFloat16);

    if (D == 64) {
        if (is_bf16) {
            sage_quant_q_int8_kernel<64, true><<<total_blks, 128, 0, stream>>>(
                q_ptr, q_int8.data_ptr<int8_t>(), scale_q.data_ptr<float>(),
                q.stride(0), q.stride(1), q.stride(2), H_q, S_q, S_q_pad64, num_q16_blocks, aligned_q);
        } else {
            sage_quant_q_int8_kernel<64, false><<<total_blks, 128, 0, stream>>>(
                q_ptr, q_int8.data_ptr<int8_t>(), scale_q.data_ptr<float>(),
                q.stride(0), q.stride(1), q.stride(2), H_q, S_q, S_q_pad64, num_q16_blocks, aligned_q);
        }
    } else {
        if (is_bf16) {
            sage_quant_q_int8_kernel<128, true><<<total_blks, 256, 0, stream>>>(
                q_ptr, q_int8.data_ptr<int8_t>(), scale_q.data_ptr<float>(),
                q.stride(0), q.stride(1), q.stride(2), H_q, S_q, S_q_pad64, num_q16_blocks, aligned_q);
        } else {
            sage_quant_q_int8_kernel<128, false><<<total_blks, 256, 0, stream>>>(
                q_ptr, q_int8.data_ptr<int8_t>(), scale_q.data_ptr<float>(),
                q.stride(0), q.stride(1), q.stride(2), H_q, S_q, S_q_pad64, num_q16_blocks, aligned_q);
        }
    }
    return {q_int8, scale_q};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> quant_k_impl(
    const torch::Tensor& k, bool smooth_k, cudaStream_t stream) {
    const int B = static_cast<int>(k.size(0));
    const int H_kv = static_cast<int>(k.size(1));
    const int S_kv = static_cast<int>(k.size(2));
    const int D = static_cast<int>(k.size(3));
    const int BH_kv = B * H_kv;
    const int S_kv_pad64 = ((S_kv + 63) / 64) * 64;
    const int num_k64_blocks = S_kv_pad64 / 64;

    const uint16_t* k_ptr = static_cast<const uint16_t*>(k.data_ptr());
    const bool aligned_k = is_aligned_bhsd_u16(k_ptr, k.stride(0), k.stride(1), k.stride(2));
    const bool is_bf16 = (k.scalar_type() == at::kBFloat16);

    torch::Tensor mean_k;
    const float* mean_k_ptr = nullptr;
    if (smooth_k) {
        mean_k = torch::empty({B, H_kv, D}, k.options().dtype(at::kFloat));
        mean_k_ptr = mean_k.data_ptr<float>();
        compute_k_mean_into(k, mean_k, stream);
    } else {
        mean_k = torch::empty({0}, k.options().dtype(at::kFloat));
    }

    auto k_int8 = torch::empty({B, H_kv, S_kv_pad64, D}, k.options().dtype(at::kChar));
    auto scale_k = torch::empty({B, H_kv, num_k64_blocks}, k.options().dtype(at::kFloat));
    const int total_blks = BH_kv * num_k64_blocks;

    #define LAUNCH_QUANT_K(HD, BF16_VAL, SMOOTH_VAL) \
        sage_quant_k_int8_kernel<HD, BF16_VAL, SMOOTH_VAL><<<total_blks, 256, 0, stream>>>( \
            k_ptr, mean_k_ptr, k_int8.data_ptr<int8_t>(), scale_k.data_ptr<float>(), \
            k.stride(0), k.stride(1), k.stride(2), H_kv, S_kv, S_kv_pad64, num_k64_blocks, aligned_k)

    if (D == 64) {
        if (is_bf16) {
            if (smooth_k) { LAUNCH_QUANT_K(64, true, true); }
            else { LAUNCH_QUANT_K(64, true, false); }
        } else {
            if (smooth_k) { LAUNCH_QUANT_K(64, false, true); }
            else { LAUNCH_QUANT_K(64, false, false); }
        }
    } else {
        if (is_bf16) {
            if (smooth_k) { LAUNCH_QUANT_K(128, true, true); }
            else { LAUNCH_QUANT_K(128, true, false); }
        } else {
            if (smooth_k) { LAUNCH_QUANT_K(128, false, true); }
            else { LAUNCH_QUANT_K(128, false, false); }
        }
    }
    #undef LAUNCH_QUANT_K

    return {k_int8, scale_k, mean_k};
}

inline std::pair<dim3, int> make_sage_fwd_grid(
    int H_kv, int gqa_ratio, int num_q_blocks, int B, bool is_causal) {
    if (!is_causal) {
        return {
            dim3(static_cast<unsigned int>(num_q_blocks * gqa_ratio),
                 static_cast<unsigned int>(H_kv),
                 static_cast<unsigned int>(B)),
            1
        };
    }
    const int group_q = (B * H_kv > 16) ? std::max(1, 16 / gqa_ratio) : 1;
    const int num_q_bands = (num_q_blocks + group_q - 1) / group_q;
    return {
        dim3(static_cast<unsigned int>(H_kv * group_q * gqa_ratio),
             static_cast<unsigned int>(num_q_bands),
             static_cast<unsigned int>(B)),
        group_q
    };
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> quant_v_int8_impl(
    const torch::Tensor& v, bool smooth_v, cudaStream_t stream) {
    const int B = static_cast<int>(v.size(0));
    const int H_kv = static_cast<int>(v.size(1));
    const int S_kv = static_cast<int>(v.size(2));
    const int D = static_cast<int>(v.size(3));
    const int BH_kv = B * H_kv;
    const int S_kv_pad64 = ((S_kv + 63) / 64) * 64;
    const int num_v64_blocks = S_kv_pad64 / 64;

    const uint16_t* v_ptr = static_cast<const uint16_t*>(v.data_ptr());
    const bool aligned_v = is_aligned_bhsd_u16(v_ptr, v.stride(0), v.stride(1), v.stride(2));
    const bool is_bf16 = (v.scalar_type() == at::kBFloat16);

    const int max_by_seq = std::max(1, (S_kv + 15) / 16);
    const int min_des = (S_kv >= 64) ? 8 : 1;
    const int raw_splits = std::min(32, std::min(max_by_seq, std::max(min_des, 288 / std::max(1, BH_kv))));
    const int rows_per_split = (S_kv + raw_splits - 1) / raw_splits;
    const int actual_splits = (S_kv + rows_per_split - 1) / rows_per_split;

    auto partial_stats = torch::empty({BH_kv, actual_splits, 3, D}, v.options().dtype(at::kFloat));
    auto scale_v_chan = torch::empty({B, H_kv, D}, v.options().dtype(at::kFloat));
    torch::Tensor mean_v;
    float* mean_v_ptr = nullptr;
    if (smooth_v) {
        mean_v = torch::empty({B, H_kv, D}, v.options().dtype(at::kFloat));
        mean_v_ptr = mean_v.data_ptr<float>();
    } else {
        mean_v = torch::empty({0}, v.options().dtype(at::kFloat));
    }

    dim3 grid_stats(static_cast<unsigned int>(BH_kv), static_cast<unsigned int>(actual_splits));
    if (D == 64) {
        if (is_bf16) {
            sage_v_channel_stats_partial_kernel<64, true><<<grid_stats, 256, 0, stream>>>(
                v_ptr, partial_stats.data_ptr<float>(), v.stride(0), v.stride(1), v.stride(2),
                H_kv, S_kv, actual_splits, rows_per_split, aligned_v);
        } else {
            sage_v_channel_stats_partial_kernel<64, false><<<grid_stats, 256, 0, stream>>>(
                v_ptr, partial_stats.data_ptr<float>(), v.stride(0), v.stride(1), v.stride(2),
                H_kv, S_kv, actual_splits, rows_per_split, aligned_v);
        }
        if (smooth_v) {
            sage_v_channel_stats_reduce_kernel<64, true><<<BH_kv, 64, 0, stream>>>(
                partial_stats.data_ptr<float>(), mean_v_ptr, scale_v_chan.data_ptr<float>(),
                actual_splits, rows_per_split, S_kv);
        } else {
            sage_v_channel_stats_reduce_kernel<64, false><<<BH_kv, 64, 0, stream>>>(
                partial_stats.data_ptr<float>(), nullptr, scale_v_chan.data_ptr<float>(),
                actual_splits, rows_per_split, S_kv);
        }
    } else {
        if (is_bf16) {
            sage_v_channel_stats_partial_kernel<128, true><<<grid_stats, 256, 0, stream>>>(
                v_ptr, partial_stats.data_ptr<float>(), v.stride(0), v.stride(1), v.stride(2),
                H_kv, S_kv, actual_splits, rows_per_split, aligned_v);
        } else {
            sage_v_channel_stats_partial_kernel<128, false><<<grid_stats, 256, 0, stream>>>(
                v_ptr, partial_stats.data_ptr<float>(), v.stride(0), v.stride(1), v.stride(2),
                H_kv, S_kv, actual_splits, rows_per_split, aligned_v);
        }
        if (smooth_v) {
            sage_v_channel_stats_reduce_kernel<128, true><<<BH_kv, 128, 0, stream>>>(
                partial_stats.data_ptr<float>(), mean_v_ptr, scale_v_chan.data_ptr<float>(),
                actual_splits, rows_per_split, S_kv);
        } else {
            sage_v_channel_stats_reduce_kernel<128, false><<<BH_kv, 128, 0, stream>>>(
                partial_stats.data_ptr<float>(), nullptr, scale_v_chan.data_ptr<float>(),
                actual_splits, rows_per_split, S_kv);
        }
    }

    auto v_int8_t = torch::empty({B, H_kv, num_v64_blocks, D, 64}, v.options().dtype(at::kChar));
    auto scale_v_tile = torch::empty({B, H_kv, num_v64_blocks}, v.options().dtype(at::kFloat));
    const int total_v_blks = BH_kv * num_v64_blocks;

    #define LAUNCH_QUANT_V_TILED(HD, BF16_VAL, SMV_VAL) \
        sage_quant_v_int8_tiled_kernel<HD, BF16_VAL, SMV_VAL><<<total_v_blks, 256, 0, stream>>>( \
            v_ptr, mean_v_ptr, scale_v_chan.data_ptr<float>(), \
            v_int8_t.data_ptr<int8_t>(), scale_v_tile.data_ptr<float>(), \
            v.stride(0), v.stride(1), v.stride(2), H_kv, S_kv, num_v64_blocks, aligned_v)

    if (D == 64) {
        if (is_bf16) {
            if (smooth_v) { LAUNCH_QUANT_V_TILED(64, true, true); }
            else { LAUNCH_QUANT_V_TILED(64, true, false); }
        } else {
            if (smooth_v) { LAUNCH_QUANT_V_TILED(64, false, true); }
            else { LAUNCH_QUANT_V_TILED(64, false, false); }
        }
    } else {
        if (is_bf16) {
            if (smooth_v) { LAUNCH_QUANT_V_TILED(128, true, true); }
            else { LAUNCH_QUANT_V_TILED(128, true, false); }
        } else {
            if (smooth_v) { LAUNCH_QUANT_V_TILED(128, false, true); }
            else { LAUNCH_QUANT_V_TILED(128, false, false); }
        }
    }
    #undef LAUNCH_QUANT_V_TILED

    return {v_int8_t, scale_v_tile, scale_v_chan, mean_v};
}

} // namespace

// ============================================================================
// PyBind11 Entrypoints
// ============================================================================
std::tuple<torch::Tensor, torch::Tensor> sage_quant_q_int8(const torch::Tensor& q) {
    TORCH_CHECK(q.is_cuda(), "q must be a CUDA tensor");
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 || q.scalar_type() == at::kHalf,
                "q must have dtype torch.bfloat16 or torch.float16");
    TORCH_CHECK(q.dim() == 4 && q.stride(3) == 1, "q must be 4D [B, H, S, D] with stride(-1) == 1");
    TORCH_CHECK(q.size(3) == 64 || q.size(3) == 128, "head_dim D must be 64 or 128");
    TORCH_CHECK(q.size(0) >= 1 && q.size(1) >= 1 && q.size(2) >= 1, "B, H, S must be >= 1");

    c10::cuda::CUDAGuard device_guard(q.device());
    check_sm75_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto res = quant_q_impl(q, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return res;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> sage_quant_k_int8(
    const torch::Tensor& k, bool smooth_k) {
    TORCH_CHECK(k.is_cuda(), "k must be a CUDA tensor");
    TORCH_CHECK(k.scalar_type() == at::kBFloat16 || k.scalar_type() == at::kHalf,
                "k must have dtype torch.bfloat16 or torch.float16");
    TORCH_CHECK(k.dim() == 4 && k.stride(3) == 1, "k must be 4D [B, H, S, D] with stride(-1) == 1");
    TORCH_CHECK(k.size(3) == 64 || k.size(3) == 128, "head_dim D must be 64 or 128");
    TORCH_CHECK(k.size(0) >= 1 && k.size(1) >= 1 && k.size(2) >= 1, "B, H, S must be >= 1");

    c10::cuda::CUDAGuard device_guard(k.device());
    check_sm75_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto res = quant_k_impl(k, smooth_k, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return res;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> sage_quant_v_int8(
    const torch::Tensor& v, bool smooth_v) {
    TORCH_CHECK(v.is_cuda(), "v must be a CUDA tensor");
    TORCH_CHECK(v.scalar_type() == at::kBFloat16 || v.scalar_type() == at::kHalf,
                "v must have dtype torch.bfloat16 or torch.float16");
    TORCH_CHECK(v.dim() == 4 && v.stride(3) == 1, "v must be 4D [B, H, S, D] with stride(-1) == 1");
    TORCH_CHECK(v.size(3) == 64 || v.size(3) == 128, "head_dim D must be 64 or 128");
    TORCH_CHECK(v.size(0) >= 1 && v.size(1) >= 1 && v.size(2) >= 1, "B, H, S must be >= 1");

    c10::cuda::CUDAGuard device_guard(v.device());
    check_sm75_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto res = quant_v_int8_impl(v, smooth_v, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return res;
}

void sm75_sage_kv_cache_update(
    const torch::Tensor& k_new,
    const torch::Tensor& v_new,
    torch::Tensor& k_int8,
    torch::Tensor& scale_k,
    torch::Tensor& v_fp16,
    torch::Tensor& scale_v,
    torch::Tensor& shift_v,
    torch::Tensor& mean_k,
    int64_t pos,
    int64_t existing_seq_len,
    bool smooth_k,
    bool compute_mean_k) {

    TORCH_CHECK(k_new.is_cuda() && v_new.is_cuda(), "k_new and v_new must be CUDA tensors");
    TORCH_CHECK(k_new.device() == v_new.device() && k_new.device() == k_int8.device(),
                "all KV cache tensors must reside on the same CUDA device");
    TORCH_CHECK(k_new.scalar_type() == at::kBFloat16 || k_new.scalar_type() == at::kHalf,
                "k_new must be torch.bfloat16 or torch.float16");
    TORCH_CHECK(v_new.scalar_type() == at::kBFloat16 || v_new.scalar_type() == at::kHalf,
                "v_new must be torch.bfloat16 or torch.float16");
    TORCH_CHECK(k_new.dim() == 4 && v_new.dim() == 4 && k_new.stride(3) == 1 && v_new.stride(3) == 1,
                "k_new and v_new must be 4D [B, H_kv, S_new, D] with stride(-1) == 1");
    TORCH_CHECK(k_int8.is_contiguous() && scale_k.is_contiguous() &&
                v_fp16.is_contiguous() && scale_v.is_contiguous() && shift_v.is_contiguous(),
                "SageKVCache storage buffers must be contiguous");

    const int64_t B = k_new.size(0);
    const int64_t H_kv = k_new.size(1);
    const int64_t S_new = k_new.size(2);
    const int64_t D = k_new.size(3);
    const int64_t max_seq_pad64 = k_int8.size(2);

    TORCH_CHECK(v_new.size(0) == B && v_new.size(1) == H_kv && v_new.size(2) == S_new && v_new.size(3) == D,
                "k_new and v_new shape mismatch");
    TORCH_CHECK(D == 64 || D == 128, "head_dim D must be 64 or 128");
    TORCH_CHECK(B >= 1 && H_kv >= 1 && S_new >= 1, "B, H_kv, S_new must be >= 1");
    TORCH_CHECK(pos >= 0 && pos + S_new <= max_seq_pad64, "KV cache write position out of capacity bounds");
    TORCH_CHECK(k_int8.size(0) == B && k_int8.size(1) == H_kv && k_int8.size(3) == D, "k_int8 shape mismatch");
    TORCH_CHECK(scale_k.size(0) == B && scale_k.size(1) == H_kv && scale_k.size(2) == max_seq_pad64,
                "scale_k shape mismatch");
    TORCH_CHECK(v_fp16.size(0) == B && v_fp16.size(1) == H_kv && v_fp16.size(2) == max_seq_pad64 && v_fp16.size(3) == D,
                "v_fp16 shape mismatch");

    if (smooth_k) {
        TORCH_CHECK(mean_k.is_contiguous() && mean_k.numel() == B * H_kv * D,
                    "mean_k must be contiguous [B, H_kv, D] float32 when smooth_k=True");
    }

    c10::cuda::CUDAGuard device_guard(k_new.device());
    check_sm75_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const uint16_t* k_ptr = static_cast<const uint16_t*>(k_new.data_ptr());
    const uint16_t* v_ptr = static_cast<const uint16_t*>(v_new.data_ptr());
    const bool aligned_k = is_aligned_bhsd_u16(k_ptr, k_new.stride(0), k_new.stride(1), k_new.stride(2));
    const bool aligned_v = is_aligned_bhsd_u16(v_ptr, v_new.stride(0), v_new.stride(1), v_new.stride(2));
    const bool k_bf16 = (k_new.scalar_type() == at::kBFloat16);
    const bool v_bf16 = (v_new.scalar_type() == at::kBFloat16);
    const float* mean_k_ptr = smooth_k ? mean_k.data_ptr<float>() : nullptr;
    const int BH_kv = static_cast<int>(B * H_kv);

    if (smooth_k && compute_mean_k) {
        compute_k_mean_into(k_new, mean_k, stream);
    }

    // Ultra-fast single-launch fused path for S_new == 1 decode tokens!
    if (S_new == 1) {
        #define LAUNCH_APPEND_ONE(HD, KBF, VBF, SMK) \
            sage_kv_cache_append_one_kernel<HD, KBF, VBF, SMK><<<BH_kv, 128, 0, stream>>>( \
                k_ptr, v_ptr, mean_k_ptr, \
                k_int8.data_ptr<int8_t>(), scale_k.data_ptr<float>(), \
                reinterpret_cast<half*>(v_fp16.data_ptr<at::Half>()), \
                scale_v.data_ptr<float>(), shift_v.data_ptr<int32_t>(), \
                k_new.stride(0), k_new.stride(1), v_new.stride(0), v_new.stride(1), \
                static_cast<int>(H_kv), static_cast<int>(max_seq_pad64), \
                static_cast<int>(pos), static_cast<int>(existing_seq_len), \
                aligned_k, aligned_v)

        auto dispatch_smk = [&]<int HD, bool KBF, bool VBF>() {
            if (smooth_k) { LAUNCH_APPEND_ONE(HD, KBF, VBF, true); }
            else { LAUNCH_APPEND_ONE(HD, KBF, VBF, false); }
        };
        auto dispatch_vbf = [&]<int HD, bool KBF>() {
            if (v_bf16) { dispatch_smk.template operator()<HD, KBF, true>(); }
            else { dispatch_smk.template operator()<HD, KBF, false>(); }
        };
        auto dispatch_kbf = [&]<int HD>() {
            if (k_bf16) { dispatch_vbf.template operator()<HD, true>(); }
            else { dispatch_vbf.template operator()<HD, false>(); }
        };
        if (D == 64) { dispatch_kbf.template operator()<64>(); }
        else { dispatch_kbf.template operator()<128>(); }
        #undef LAUNCH_APPEND_ONE

        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    // Multi-token prefill / chunk update path
    const int k_blks_per_head = static_cast<int>((S_new + 15) / 16);
    const int total_k_blks = BH_kv * k_blks_per_head;
    const int k_threads = (D == 128) ? 256 : 128;

    #define LAUNCH_QUANT_K_CHUNK(HD, KBF, SMK) \
        sage_kv_cache_quant_k_chunk_kernel<HD, KBF, SMK><<<total_k_blks, k_threads, 0, stream>>>( \
            k_ptr, mean_k_ptr, k_int8.data_ptr<int8_t>(), scale_k.data_ptr<float>(), \
            k_new.stride(0), k_new.stride(1), k_new.stride(2), \
            static_cast<int>(H_kv), static_cast<int>(S_new), static_cast<int>(max_seq_pad64), \
            static_cast<int>(pos), k_blks_per_head, aligned_k)

    if (D == 64) {
        if (k_bf16) {
            if (smooth_k) { LAUNCH_QUANT_K_CHUNK(64, true, true); }
            else { LAUNCH_QUANT_K_CHUNK(64, true, false); }
        } else {
            if (smooth_k) { LAUNCH_QUANT_K_CHUNK(64, false, true); }
            else { LAUNCH_QUANT_K_CHUNK(64, false, false); }
        }
    } else {
        if (k_bf16) {
            if (smooth_k) { LAUNCH_QUANT_K_CHUNK(128, true, true); }
            else { LAUNCH_QUANT_K_CHUNK(128, true, false); }
        } else {
            if (smooth_k) { LAUNCH_QUANT_K_CHUNK(128, false, true); }
            else { LAUNCH_QUANT_K_CHUNK(128, false, false); }
        }
    }
    #undef LAUNCH_QUANT_K_CHUNK

    if (v_bf16) {
        auto chunk_max_u32 = torch::zeros({BH_kv}, v_new.options().dtype(at::kUInt32));
        const int splits = choose_seq_splits(BH_kv, static_cast<int>(S_new));
        dim3 grid_vmax(BH_kv, splits);
        if (D == 64) {
            sage_v_head_max_bf16_kernel<64><<<grid_vmax, 256, 0, stream>>>(
                v_ptr, chunk_max_u32.data_ptr<uint32_t>(),
                v_new.stride(0), v_new.stride(1), v_new.stride(2),
                static_cast<int>(H_kv), static_cast<int>(S_new), splits, aligned_v);
            sage_kv_cache_update_v_scale_and_rescale_kernel<64><<<BH_kv, 256, 0, stream>>>(
                chunk_max_u32.data_ptr<uint32_t>(),
                reinterpret_cast<half*>(v_fp16.data_ptr<at::Half>()),
                scale_v.data_ptr<float>(), shift_v.data_ptr<int32_t>(),
                static_cast<int>(max_seq_pad64), static_cast<int>(pos),
                static_cast<int>(S_new), static_cast<int>(existing_seq_len));
        } else {
            sage_v_head_max_bf16_kernel<128><<<grid_vmax, 256, 0, stream>>>(
                v_ptr, chunk_max_u32.data_ptr<uint32_t>(),
                v_new.stride(0), v_new.stride(1), v_new.stride(2),
                static_cast<int>(H_kv), static_cast<int>(S_new), splits, aligned_v);
            sage_kv_cache_update_v_scale_and_rescale_kernel<128><<<BH_kv, 256, 0, stream>>>(
                chunk_max_u32.data_ptr<uint32_t>(),
                reinterpret_cast<half*>(v_fp16.data_ptr<at::Half>()),
                scale_v.data_ptr<float>(), shift_v.data_ptr<int32_t>(),
                static_cast<int>(max_seq_pad64), static_cast<int>(pos),
                static_cast<int>(S_new), static_cast<int>(existing_seq_len));
        }
    }

    const int rows_per_v_cta = 256 / (static_cast<int>(D) / 8);
    const int v_blks_per_head = (static_cast<int>(S_new) + rows_per_v_cta - 1) / rows_per_v_cta;
    const int total_v_blks = BH_kv * v_blks_per_head;
    if (D == 64) {
        if (v_bf16) {
            sage_kv_cache_pack_v_chunk_kernel<64, true><<<total_v_blks, 256, 0, stream>>>(
                v_ptr, shift_v.data_ptr<int32_t>(), scale_v.data_ptr<float>(), shift_v.data_ptr<int32_t>(),
                reinterpret_cast<half*>(v_fp16.data_ptr<at::Half>()),
                v_new.stride(0), v_new.stride(1), v_new.stride(2),
                static_cast<int>(H_kv), static_cast<int>(S_new), static_cast<int>(max_seq_pad64),
                static_cast<int>(pos), v_blks_per_head, aligned_v);
        } else {
            sage_kv_cache_pack_v_chunk_kernel<64, false><<<total_v_blks, 256, 0, stream>>>(
                v_ptr, shift_v.data_ptr<int32_t>(), scale_v.data_ptr<float>(), shift_v.data_ptr<int32_t>(),
                reinterpret_cast<half*>(v_fp16.data_ptr<at::Half>()),
                v_new.stride(0), v_new.stride(1), v_new.stride(2),
                static_cast<int>(H_kv), static_cast<int>(S_new), static_cast<int>(max_seq_pad64),
                static_cast<int>(pos), v_blks_per_head, aligned_v);
        }
    } else {
        if (v_bf16) {
            sage_kv_cache_pack_v_chunk_kernel<128, true><<<total_v_blks, 256, 0, stream>>>(
                v_ptr, shift_v.data_ptr<int32_t>(), scale_v.data_ptr<float>(), shift_v.data_ptr<int32_t>(),
                reinterpret_cast<half*>(v_fp16.data_ptr<at::Half>()),
                v_new.stride(0), v_new.stride(1), v_new.stride(2),
                static_cast<int>(H_kv), static_cast<int>(S_new), static_cast<int>(max_seq_pad64),
                static_cast<int>(pos), v_blks_per_head, aligned_v);
        } else {
            sage_kv_cache_pack_v_chunk_kernel<128, false><<<total_v_blks, 256, 0, stream>>>(
                v_ptr, shift_v.data_ptr<int32_t>(), scale_v.data_ptr<float>(), shift_v.data_ptr<int32_t>(),
                reinterpret_cast<half*>(v_fp16.data_ptr<at::Half>()),
                v_new.stride(0), v_new.stride(1), v_new.stride(2),
                static_cast<int>(H_kv), static_cast<int>(S_new), static_cast<int>(max_seq_pad64),
                static_cast<int>(pos), v_blks_per_head, aligned_v);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor sm75_sage_attn_kvcache_fwd(
    const torch::Tensor& q,
    const torch::Tensor& k_int8,
    const torch::Tensor& scale_k,
    const torch::Tensor& v_fp16,
    const torch::Tensor& scale_v,
    int64_t seq_len_kv,
    bool is_causal,
    int64_t causal_q_offset,
    double softmax_scale,
    int64_t out_dtype_code,
    int64_t num_splits_override) {

    TORCH_CHECK(q.is_cuda() && k_int8.is_cuda() && scale_k.is_cuda() && v_fp16.is_cuda() && scale_v.is_cuda(),
                "Q and SageKVCache tensors must be CUDA tensors");
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 || q.scalar_type() == at::kHalf,
                "Q must have dtype torch.bfloat16 or torch.float16");
    TORCH_CHECK(q.dim() == 4 && q.stride(3) == 1, "Q must be 4D [B, H_q, S_q, D] with stride(-1) == 1");
    TORCH_CHECK(k_int8.is_contiguous() && scale_k.is_contiguous() && v_fp16.is_contiguous() && scale_v.is_contiguous(),
                "SageKVCache buffers must be contiguous");

    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t S_q = q.size(2);
    const int64_t D = q.size(3);
    const int64_t H_kv = k_int8.size(1);
    const int64_t max_seq_pad64 = k_int8.size(2);

    TORCH_CHECK(D == 64 || D == 128, "head_dim D must be 64 or 128");
    TORCH_CHECK(H_kv >= 1 && (H_q % H_kv == 0), "H_q must be an integer multiple of H_kv");
    TORCH_CHECK(B >= 1 && S_q >= 1 && seq_len_kv >= 1 && seq_len_kv <= max_seq_pad64,
                "Invalid B, S_q, or seq_len_kv against cache capacity");
    TORCH_CHECK(k_int8.size(0) == B && k_int8.size(3) == D, "k_int8 shape mismatch");
    TORCH_CHECK(out_dtype_code >= 0 && out_dtype_code <= 2, "Invalid out_dtype_code");

    c10::cuda::CUDAGuard device_guard(q.device());
    check_sm75_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    at::ScalarType out_st = (out_dtype_code == 0)
        ? at::kHalf
        : ((out_dtype_code == 1) ? at::kBFloat16 : at::kFloat);
    auto out = torch::empty({B, H_q, S_q, D}, q.options().dtype(out_st));
    const OutType out_t = static_cast<OutType>(out_dtype_code);

    constexpr double LOG2E_D = 1.44269504088896340736;
    const float sm_scale_log2e = static_cast<float>(softmax_scale * LOG2E_D);
    const int gqa_ratio = static_cast<int>(H_q / H_kv);
    const int64_t total_q_vecs = S_q * gqa_ratio;

    // Decode & small-chunk route: GQA-grouped Split-KV with inline per-row Q quantization
    if (S_q <= 16 || total_q_vecs <= 64) {
        const int num_q_tiles = static_cast<int>((total_q_vecs + 15) / 16);
        const int64_t base_ctas = B * H_kv * num_q_tiles;
        TORCH_CHECK(base_ctas <= 2147483647LL, "Split-KV base_ctas exceeds CUDA maxGridSize.x");

        const int total_kv_tiles = static_cast<int>((seq_len_kv + 63) / 64);
        const int num_splits = choose_decode_kv_splits(
            static_cast<int>(D), base_ctas, total_kv_tiles, num_splits_override);

        torch::Tensor o_partial;
        torch::Tensor lse_partial;
        float* o_part_ptr = nullptr;
        float* lse_part_ptr = nullptr;
        if (num_splits > 1) {
            o_partial = torch::empty({num_splits, B, H_q, S_q, D}, q.options().dtype(at::kFloat));
            lse_partial = torch::empty({num_splits, B, H_q, S_q}, q.options().dtype(at::kFloat));
            o_part_ptr = o_partial.data_ptr<float>();
            lse_part_ptr = lse_partial.data_ptr<float>();
        }

        const uint16_t* q_ptr = static_cast<const uint16_t*>(q.data_ptr());
        const bool aligned_q = is_aligned_bhsd_u16(q_ptr, q.stride(0), q.stride(1), q.stride(2));
        const bool q_bf16 = (q.scalar_type() == at::kBFloat16);

        dim3 grid(static_cast<unsigned int>(base_ctas), static_cast<unsigned int>(num_splits), 1);

        #define LAUNCH_SPLITKV_DEC(HD, QBF, CAUSAL_VAL) \
            sm75_sage_splitkv_decode_kernel<HD, QBF, CAUSAL_VAL><<<grid, 128, 0, stream>>>( \
                q_ptr, \
                k_int8.data_ptr<int8_t>(), scale_k.data_ptr<float>(), \
                reinterpret_cast<const half*>(v_fp16.data_ptr<at::Half>()), \
                scale_v.data_ptr<float>(), \
                out.data_ptr(), o_part_ptr, lse_part_ptr, out_t, \
                q.stride(0), q.stride(1), q.stride(2), \
                static_cast<int>(H_q), static_cast<int>(H_kv), gqa_ratio, \
                static_cast<int>(S_q), static_cast<int>(seq_len_kv), static_cast<int>(max_seq_pad64), \
                num_q_tiles, num_splits, static_cast<int>(causal_q_offset), \
                sm_scale_log2e, aligned_q)

        if (D == 64) {
            if (q_bf16) {
                if (is_causal) { LAUNCH_SPLITKV_DEC(64, true, true); }
                else { LAUNCH_SPLITKV_DEC(64, true, false); }
            } else {
                if (is_causal) { LAUNCH_SPLITKV_DEC(64, false, true); }
                else { LAUNCH_SPLITKV_DEC(64, false, false); }
            }
        } else {
            if (q_bf16) {
                if (is_causal) { LAUNCH_SPLITKV_DEC(128, true, true); }
                else { LAUNCH_SPLITKV_DEC(128, true, false); }
            } else {
                if (is_causal) { LAUNCH_SPLITKV_DEC(128, false, true); }
                else { LAUNCH_SPLITKV_DEC(128, false, false); }
            }
        }
        #undef LAUNCH_SPLITKV_DEC

        if (num_splits > 1) {
            const int64_t total_q_rows = B * H_q * S_q;
            TORCH_CHECK(total_q_rows <= 2147483647LL, "Combine grid exceeds CUDA maxGridSize.x");
            if (D == 64) {
                sm75_sage_splitkv_combine_kernel<64>
                    <<<static_cast<unsigned int>(total_q_rows), 32, 0, stream>>>(
                        o_part_ptr, lse_part_ptr, out.data_ptr(), out_t, total_q_rows, num_splits);
            } else {
                sm75_sage_splitkv_combine_kernel<128>
                    <<<static_cast<unsigned int>(total_q_rows), 64, 0, stream>>>(
                        o_part_ptr, lse_part_ptr, out.data_ptr(), out_t, total_q_rows, num_splits);
            }
        }

        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
    }

    // Large-S_q prefill route directly against cached (k_int8, per-token scale_k, v_fp16, scale_v)
    auto [q_int8, scale_q] = quant_q_impl(q, stream);
    const int S_q_pad64 = static_cast<int>(q_int8.size(2));
    const int num_q_blocks = S_q_pad64 / 64;
    auto [grid, group_q] = make_sage_fwd_grid(
        static_cast<int>(H_kv), gqa_ratio, num_q_blocks, static_cast<int>(B), is_causal);

    if (D == 64) {
        if (is_causal) {
            sm75_sage_attn_fwd_kernel<64, true, true, true><<<grid, 128, 0, stream>>>(
                q_int8.data_ptr<int8_t>(), scale_q.data_ptr<float>(),
                k_int8.data_ptr<int8_t>(), scale_k.data_ptr<float>(),
                reinterpret_cast<const half*>(v_fp16.data_ptr<at::Half>()),
                scale_v.data_ptr<float>(), out.data_ptr(), out_t,
                0, 0, D,
                static_cast<int>(H_q), static_cast<int>(H_kv), gqa_ratio,
                static_cast<int>(S_q), static_cast<int>(seq_len_kv), S_q_pad64, static_cast<int>(max_seq_pad64),
                num_q_blocks, group_q,
                static_cast<int>(causal_q_offset), sm_scale_log2e, true);
        } else {
            sm75_sage_attn_fwd_kernel<64, false, true, true><<<grid, 128, 0, stream>>>(
                q_int8.data_ptr<int8_t>(), scale_q.data_ptr<float>(),
                k_int8.data_ptr<int8_t>(), scale_k.data_ptr<float>(),
                reinterpret_cast<const half*>(v_fp16.data_ptr<at::Half>()),
                scale_v.data_ptr<float>(), out.data_ptr(), out_t,
                0, 0, D,
                static_cast<int>(H_q), static_cast<int>(H_kv), gqa_ratio,
                static_cast<int>(S_q), static_cast<int>(seq_len_kv), S_q_pad64, static_cast<int>(max_seq_pad64),
                num_q_blocks, group_q,
                static_cast<int>(causal_q_offset), sm_scale_log2e, true);
        }
    } else {
        if (is_causal) {
            sm75_sage_attn_fwd_kernel<128, true, true, true><<<grid, 128, 0, stream>>>(
                q_int8.data_ptr<int8_t>(), scale_q.data_ptr<float>(),
                k_int8.data_ptr<int8_t>(), scale_k.data_ptr<float>(),
                reinterpret_cast<const half*>(v_fp16.data_ptr<at::Half>()),
                scale_v.data_ptr<float>(), out.data_ptr(), out_t,
                0, 0, D,
                static_cast<int>(H_q), static_cast<int>(H_kv), gqa_ratio,
                static_cast<int>(S_q), static_cast<int>(seq_len_kv), S_q_pad64, static_cast<int>(max_seq_pad64),
                num_q_blocks, group_q,
                static_cast<int>(causal_q_offset), sm_scale_log2e, true);
        } else {
            sm75_sage_attn_fwd_kernel<128, false, true, true><<<grid, 128, 0, stream>>>(
                q_int8.data_ptr<int8_t>(), scale_q.data_ptr<float>(),
                k_int8.data_ptr<int8_t>(), scale_k.data_ptr<float>(),
                reinterpret_cast<const half*>(v_fp16.data_ptr<at::Half>()),
                scale_v.data_ptr<float>(), out.data_ptr(), out_t,
                0, 0, D,
                static_cast<int>(H_q), static_cast<int>(H_kv), gqa_ratio,
                static_cast<int>(S_q), static_cast<int>(seq_len_kv), S_q_pad64, static_cast<int>(max_seq_pad64),
                num_q_blocks, group_q,
                static_cast<int>(causal_q_offset), sm_scale_log2e, true);
        }
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor sm75_sage_attn_fwd(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    bool is_causal,
    double softmax_scale,
    bool smooth_k,
    int64_t out_dtype_code,
    int64_t pv_quant_code,
    bool smooth_v,
    c10::optional<torch::Tensor> block_mask) {

    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "Q, K, V must be CUDA tensors");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(), "Q, K, V must reside on the same device");
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 || q.scalar_type() == at::kHalf,
                "Q must have dtype torch.bfloat16 or torch.float16");
    TORCH_CHECK(k.scalar_type() == at::kBFloat16 || k.scalar_type() == at::kHalf,
                "K must have dtype torch.bfloat16 or torch.float16");
    TORCH_CHECK(v.scalar_type() == at::kBFloat16 || v.scalar_type() == at::kHalf,
                "V must have dtype torch.bfloat16 or torch.float16");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "Q, K, V must be 4D [B, H, S, D]");
    TORCH_CHECK(q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1,
                "Q, K, V must have contiguous head_dim (stride(-1) == 1)");

    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t S_q = q.size(2);
    const int64_t D = q.size(3);
    const int64_t H_kv = k.size(1);
    const int64_t S_kv = k.size(2);

    TORCH_CHECK(k.size(0) == B && v.size(0) == B, "Batch size mismatch across Q, K, V");
    TORCH_CHECK(v.size(1) == H_kv && v.size(2) == S_kv, "K and V shape mismatch");
    TORCH_CHECK(k.size(3) == D && v.size(3) == D, "head_dim mismatch across Q, K, V");
    TORCH_CHECK(D == 64 || D == 128, "sm75_sage_attn_fwd supports head_dim in {64, 128}");
    TORCH_CHECK(H_kv >= 1 && (H_q % H_kv == 0), "num_heads must be an integer multiple of num_kv_heads");
    TORCH_CHECK(B >= 1 && S_q >= 1 && S_kv >= 1, "B, S_q, S_kv must be >= 1");
    TORCH_CHECK(out_dtype_code >= 0 && out_dtype_code <= 2, "Invalid out_dtype_code");
    TORCH_CHECK(pv_quant_code == 0 || pv_quant_code == 1, "Invalid pv_quant_code (expected 0=fp16, 1=int8)");

    c10::cuda::CUDAGuard device_guard(q.device());
    check_sm75_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // 1. Pre-pass: INT8 quantize Q (BLK_Q=16) and K (BLK_K=64, optional K-smoothing)
    auto [q_int8, scale_q] = quant_q_impl(q, stream);
    auto [k_int8, scale_k, _mean_k] = quant_k_impl(k, smooth_k, stream);
    _mean_k = torch::Tensor();

    const int S_q_pad64 = static_cast<int>(q_int8.size(2));
    const int S_kv_pad64 = static_cast<int>(k_int8.size(2));

    at::ScalarType out_st = (out_dtype_code == 0)
        ? at::kHalf
        : ((out_dtype_code == 1) ? at::kBFloat16 : at::kFloat);
    const OutType out_t = static_cast<OutType>(out_dtype_code);

    constexpr double LOG2E_D = 1.44269504088896340736;
    const float sm_scale_log2e = static_cast<float>(softmax_scale * LOG2E_D);
    const int num_q_blocks = S_q_pad64 / 64;
    const int gqa_ratio = static_cast<int>(H_q / H_kv);
    auto [grid, group_q] = make_sage_fwd_grid(
        static_cast<int>(H_kv), gqa_ratio, num_q_blocks, static_cast<int>(B), is_causal);

    // 2A. Full-IMMA SageAttention-2 path (pv_quant="int8": IMMA.8816.S8.S8 for both Q@K^T and P@V!)
    const bool use_sparse = block_mask.has_value() && block_mask.value().defined();
    if (use_sparse) {
        TORCH_CHECK(pv_quant_code == 1, "block_mask (SpargeAttn) requires pv_quant='int8' (pv_quant_code == 1)");
    }
    if (pv_quant_code == 1) {
        const uint32_t* mask_ptr = nullptr;
        int num_k_words = 0;
        torch::Tensor mask_contig;
        if (use_sparse) {
            mask_contig = block_mask.value().contiguous();
            const int num_k_tiles = S_kv_pad64 / 64;
            num_k_words = (num_k_tiles + 31) / 32;
            TORCH_CHECK(mask_contig.is_cuda() && mask_contig.device() == q.device(),
                        "block_mask must reside on the same CUDA device as Q");
            TORCH_CHECK(mask_contig.scalar_type() == at::kInt || mask_contig.scalar_type() == at::kUInt32,
                        "block_mask must have dtype int32 or uint32");
            TORCH_CHECK(mask_contig.dim() == 4 &&
                        mask_contig.size(0) == B &&
                        mask_contig.size(1) == H_q &&
                        mask_contig.size(2) == num_q_blocks &&
                        mask_contig.size(3) == num_k_words,
                        "block_mask shape mismatch; expected [B, H_q, ceil(S_q/64), ceil(ceil(S_kv/64)/32)]");
            mask_ptr = reinterpret_cast<const uint32_t*>(mask_contig.data_ptr());
        }

        auto [v_int8_t, scale_v_tile, scale_v_chan, mean_v] = quant_v_int8_impl(v, smooth_v, stream);
        auto out = torch::empty({B, H_q, S_q, D}, q.options().dtype(out_st));
        const float* mean_v_ptr = smooth_v ? mean_v.data_ptr<float>() : nullptr;

        #define LAUNCH_SAGE_IMMA_PV(HD, CAUSAL_VAL, SMV_VAL, SPARSE_VAL) \
            sm75_sage_attn_imma_pv_kernel<HD, CAUSAL_VAL, SMV_VAL, true, SPARSE_VAL><<<grid, 128, 0, stream>>>( \
                q_int8.data_ptr<int8_t>(), scale_q.data_ptr<float>(), \
                k_int8.data_ptr<int8_t>(), scale_k.data_ptr<float>(), \
                v_int8_t.data_ptr<int8_t>(), scale_v_tile.data_ptr<float>(), \
                scale_v_chan.data_ptr<float>(), mean_v_ptr, \
                out.data_ptr(), out_t, \
                static_cast<int>(H_q), static_cast<int>(H_kv), gqa_ratio, \
                static_cast<int>(S_q), static_cast<int>(S_kv), S_q_pad64, S_kv_pad64, \
                num_q_blocks, group_q, sm_scale_log2e, mask_ptr, num_k_words)

        auto dispatch_sparse = [&]<int HD, bool CAUSAL_V, bool SMV_V>() {
            if (use_sparse) { LAUNCH_SAGE_IMMA_PV(HD, CAUSAL_V, SMV_V, true); }
            else { LAUNCH_SAGE_IMMA_PV(HD, CAUSAL_V, SMV_V, false); }
        };
        auto dispatch_smv = [&]<int HD, bool CAUSAL_V>() {
            if (smooth_v) { dispatch_sparse.template operator()<HD, CAUSAL_V, true>(); }
            else { dispatch_sparse.template operator()<HD, CAUSAL_V, false>(); }
        };
        auto dispatch_causal = [&]<int HD>() {
            if (is_causal) { dispatch_smv.template operator()<HD, true>(); }
            else { dispatch_smv.template operator()<HD, false>(); }
        };
        if (D == 64) { dispatch_causal.template operator()<64>(); }
        else { dispatch_causal.template operator()<128>(); }
        #undef LAUNCH_SAGE_IMMA_PV

        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
    }

    // 2B. Backward-compatible SageAttention-1 path (pv_quant="fp16": lossless 2^E V + HMMA.1688.F32 P@V)
    const bool v_is_bf16 = (v.scalar_type() == at::kBFloat16);
    torch::Tensor v_fp16_buf;
    torch::Tensor scale_v_buf;
    const half* v_fp16_ptr = nullptr;
    const float* scale_v_ptr = nullptr;
    bool aligned_v = true;

    if (v_is_bf16) {
        const int BH_kv = static_cast<int>(B * H_kv);
        const int num_v64_blocks = S_kv_pad64 / 64;
        auto head_max_u32 = torch::zeros({BH_kv}, v.options().dtype(at::kUInt32));
        v_fp16_buf = torch::empty({B, H_kv, S_kv_pad64, D}, v.options().dtype(at::kHalf));
        scale_v_buf = torch::empty({BH_kv}, v.options().dtype(at::kFloat));

        const uint16_t* v_raw_ptr = reinterpret_cast<const uint16_t*>(v.data_ptr<at::BFloat16>());
        const bool v_in_aligned = is_aligned_bhsd_u16(v_raw_ptr, v.stride(0), v.stride(1), v.stride(2));
        const int splits = choose_seq_splits(BH_kv, static_cast<int>(S_kv));
        dim3 grid_vmax(BH_kv, splits);
        const int total_v_blks = BH_kv * num_v64_blocks;

        if (D == 64) {
            sage_v_head_max_bf16_kernel<64><<<grid_vmax, 256, 0, stream>>>(
                v_raw_ptr, head_max_u32.data_ptr<uint32_t>(),
                v.stride(0), v.stride(1), v.stride(2),
                static_cast<int>(H_kv), static_cast<int>(S_kv), splits, v_in_aligned);
            sage_pack_v_pow2_bf16_kernel<64><<<total_v_blks, 256, 0, stream>>>(
                v_raw_ptr, head_max_u32.data_ptr<uint32_t>(),
                reinterpret_cast<half*>(v_fp16_buf.data_ptr<at::Half>()),
                scale_v_buf.data_ptr<float>(),
                v.stride(0), v.stride(1), v.stride(2),
                static_cast<int>(H_kv), static_cast<int>(S_kv), S_kv_pad64, num_v64_blocks, v_in_aligned);
        } else {
            sage_v_head_max_bf16_kernel<128><<<grid_vmax, 256, 0, stream>>>(
                v_raw_ptr, head_max_u32.data_ptr<uint32_t>(),
                v.stride(0), v.stride(1), v.stride(2),
                static_cast<int>(H_kv), static_cast<int>(S_kv), splits, v_in_aligned);
            sage_pack_v_pow2_bf16_kernel<128><<<total_v_blks, 256, 0, stream>>>(
                v_raw_ptr, head_max_u32.data_ptr<uint32_t>(),
                reinterpret_cast<half*>(v_fp16_buf.data_ptr<at::Half>()),
                scale_v_buf.data_ptr<float>(),
                v.stride(0), v.stride(1), v.stride(2),
                static_cast<int>(H_kv), static_cast<int>(S_kv), S_kv_pad64, num_v64_blocks, v_in_aligned);
        }
        v_fp16_ptr = reinterpret_cast<const half*>(v_fp16_buf.data_ptr<at::Half>());
        scale_v_ptr = scale_v_buf.data_ptr<float>();
    } else {
        v_fp16_ptr = reinterpret_cast<const half*>(v.data_ptr<at::Half>());
        aligned_v = is_aligned_bhsd_u16(
            reinterpret_cast<const uint16_t*>(v_fp16_ptr), v.stride(0), v.stride(1), v.stride(2));
    }

    auto out = torch::empty({B, H_q, S_q, D}, q.options().dtype(out_st));

    #define LAUNCH_SAGE_FWD(HD, CAUSAL_VAL, VPAD_VAL) \
        sm75_sage_attn_fwd_kernel<HD, CAUSAL_VAL, VPAD_VAL, false><<<grid, 128, 0, stream>>>( \
            q_int8.data_ptr<int8_t>(), scale_q.data_ptr<float>(), \
            k_int8.data_ptr<int8_t>(), scale_k.data_ptr<float>(), \
            v_fp16_ptr, scale_v_ptr, out.data_ptr(), out_t, \
            v.stride(0), v.stride(1), v.stride(2), \
            static_cast<int>(H_q), static_cast<int>(H_kv), gqa_ratio, \
            static_cast<int>(S_q), static_cast<int>(S_kv), S_q_pad64, S_kv_pad64, \
            num_q_blocks, group_q, \
            0, sm_scale_log2e, aligned_v)

    if (D == 64) {
        if (is_causal) {
            if (v_is_bf16) { LAUNCH_SAGE_FWD(64, true, true); }
            else { LAUNCH_SAGE_FWD(64, true, false); }
        } else {
            if (v_is_bf16) { LAUNCH_SAGE_FWD(64, false, true); }
            else { LAUNCH_SAGE_FWD(64, false, false); }
        }
    } else {
        if (is_causal) {
            if (v_is_bf16) { LAUNCH_SAGE_FWD(128, true, true); }
            else { LAUNCH_SAGE_FWD(128, true, false); }
        } else {
            if (v_is_bf16) { LAUNCH_SAGE_FWD(128, false, true); }
            else { LAUNCH_SAGE_FWD(128, false, false); }
        }
    }
    #undef LAUNCH_SAGE_FWD

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sage_quant_q_int8", &sage_quant_q_int8, "SM 7.5 SageAttention per-16-row Q INT8 quantizer");
    m.def("sage_quant_k_int8", &sage_quant_k_int8, "SM 7.5 SageAttention per-64-row K INT8 quantizer (+ smooth-K)");
    m.def("sage_quant_v_int8", &sage_quant_v_int8, "SM 7.5 SageAttention-2 transposed tile V INT8 quantizer (+ smooth-V)");
    m.def("sm75_sage_kv_cache_update", &sm75_sage_kv_cache_update, "SM 7.5 SageKVCache incremental INT8/FP16 update");
    m.def("sm75_sage_attn_kvcache_fwd", &sm75_sage_attn_kvcache_fwd, "SM 7.5 SageKVCache Split-KV decode & prefill forward");
    m.def(
        "sm75_sage_attn_fwd",
        &sm75_sage_attn_fwd,
        "SM 7.5 SageAttention-1/2 fused forward pass",
        py::arg("q"),
        py::arg("k"),
        py::arg("v"),
        py::arg("is_causal"),
        py::arg("softmax_scale"),
        py::arg("smooth_k"),
        py::arg("out_dtype_code"),
        py::arg("pv_quant_code") = 0,
        py::arg("smooth_v") = true,
        py::arg("block_mask") = py::none());
}
