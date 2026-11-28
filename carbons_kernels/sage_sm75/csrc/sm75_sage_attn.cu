// SM 7.5 (Turing) SageAttention-1:
//   1. O(S*D) Vectorized Pre-Pass (LDG.E.128):
//      - Optional deterministic per-KV-head channel mean K-smoothing (K_tilde = K - mean_s(K))
//      - Symmetric INT8 quantization per 16-row Q warp-tile (BLK_Q=16) and 64-row K tile (BLK_K=64)
//      - Lossless per-KV-head 2^E BF16->FP16 micro-scaling on V (skipped zero-copy when V is FP16)
//   2. Fused Online-Softmax Attention Kernel (sm75_sage_attn_fwd_kernel):
//      - Q_int8 @ K_int8^T on 2x-rate INT8 Tensor Cores (mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32)
//      - Base-2 FP32 Online Softmax (causal & non-causal, GQA, arbitrary unaligned S_q / S_kv, O(1) extra VRAM)
//      - P_fp16 @ V_fp16 on full-rate FP16 Tensor Cores (mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 + LDSM)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>

namespace {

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
        #pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const int r = p * ROWS_PER_PASS + r_in_pass;
            const uint4 vec = __ldg(reinterpret_cast<const uint4*>(
                v_head + static_cast<int64_t>(kv_start + r) * D + col));
            *reinterpret_cast<uint4*>(smem_v + swiz_hd_offset<D>(r, col)) = vec;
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

template <int D, bool CAUSAL, bool V_PADDED>
__global__ __launch_bounds__(128) void sm75_sage_attn_fwd_kernel(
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
    uint16_t* const smem_s8_b16 = reinterpret_cast<uint16_t*>(smem_buf);

    const int h_q = blockIdx.x;
    const int h_kv = h_q / gqa_ratio;
    const int num_q_blocks = gridDim.y;
    const int q_block = CAUSAL ? (num_q_blocks - 1 - static_cast<int>(blockIdx.y)) : static_cast<int>(blockIdx.y);
    const int b = blockIdx.z;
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

    const int max_q_in_cta = min(q_start + Br - 1, S_q - 1);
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
    const float* scale_k_head = scale_K + bh_kv * (S_kv_pad64 / 64);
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

            // 2. Per-tile FP32 dequant + base-2 Online Softmax -> FP16 P fragments
            const float tile_scale = sq_log2e * __ldg(scale_k_head + kt);
            const bool check_bounds = (CAUSAL && (kv_start + (Bc - 1) > q_start)) || (kv_start + Bc > S_kv);

            float s_f32[N_BC][4];
            #pragma unroll
            for (int nb = 0; nb < N_BC; ++nb) {
                s_f32[nb][0] = __int2float_rn(s_lo[nb][0]) * tile_scale;
                s_f32[nb][1] = __int2float_rn(s_lo[nb][1]) * tile_scale;
                s_f32[nb][2] = __int2float_rn(s_hi[nb][0]) * tile_scale;
                s_f32[nb][3] = __int2float_rn(s_hi[nb][1]) * tile_scale;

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
            for (int nb = 0; nb < N_BC; ++nb) {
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

        // 3. Load V_fp16 [64, D] into swizzled shared memory
        __syncthreads();
        load_v_fp16_tile_to_smem<D, V_PADDED>(v_head, stride_vs, kv_start, S_kv, smem_buf, aligned_v);
        __syncthreads();

        // 4. Prefetch K_int8[kt + 1] while accumulating O += P @ V on HMMA.1688.F32 + LDSM.trans
        uint4 next_k[S8_PASSES];
        if (kt + 1 < num_kv_tiles) {
            const int next_kv_start = (kt + 1) * Bc;
            #pragma unroll
            for (int p = 0; p < S8_PASSES; ++p) {
                const int r = p * S8_ROWS_PER_PASS + s8_row_in_pass;
                next_k[p] = __ldg(reinterpret_cast<const uint4*>(
                    k_head_s8 + static_cast<int64_t>(next_kv_start + r) * D + s8_col_bytes));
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

torch::Tensor sm75_sage_attn_fwd(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    bool is_causal,
    double softmax_scale,
    bool smooth_k,
    int64_t out_dtype_code) {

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

    c10::cuda::CUDAGuard device_guard(q.device());
    check_sm75_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // 1. Pre-pass: INT8 quantize Q (BLK_Q=16) and K (BLK_K=64, optional K-smoothing)
    auto [q_int8, scale_q] = quant_q_impl(q, stream);
    auto [k_int8, scale_k, _mean_k] = quant_k_impl(k, smooth_k, stream);

    const int S_q_pad64 = static_cast<int>(q_int8.size(2));
    const int S_kv_pad64 = static_cast<int>(k_int8.size(2));

    // 2. Pre-pass on V: lossless per-KV-head 2^E BF16->FP16 micro-scaling (zero-copy when V is FP16)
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

    // 3. Allocate output & launch fused SM 7.5 SageAttention-1 kernel
    at::ScalarType out_st = (out_dtype_code == 0)
        ? at::kHalf
        : ((out_dtype_code == 1) ? at::kBFloat16 : at::kFloat);
    auto out = torch::empty({B, H_q, S_q, D}, q.options().dtype(out_st));
    const OutType out_t = static_cast<OutType>(out_dtype_code);

    constexpr double LOG2E_D = 1.44269504088896340736;
    const float sm_scale_log2e = static_cast<float>(softmax_scale * LOG2E_D);
    const int num_q_blocks = S_q_pad64 / 64;
    const int gqa_ratio = static_cast<int>(H_q / H_kv);
    dim3 grid(static_cast<unsigned int>(H_q), static_cast<unsigned int>(num_q_blocks), static_cast<unsigned int>(B));

    #define LAUNCH_SAGE_FWD(HD, CAUSAL_VAL, VPAD_VAL) \
        sm75_sage_attn_fwd_kernel<HD, CAUSAL_VAL, VPAD_VAL><<<grid, 128, 0, stream>>>( \
            q_int8.data_ptr<int8_t>(), scale_q.data_ptr<float>(), \
            k_int8.data_ptr<int8_t>(), scale_k.data_ptr<float>(), \
            v_fp16_ptr, scale_v_ptr, out.data_ptr(), out_t, \
            v.stride(0), v.stride(1), v.stride(2), \
            static_cast<int>(H_q), static_cast<int>(H_kv), gqa_ratio, \
            static_cast<int>(S_q), static_cast<int>(S_kv), S_q_pad64, S_kv_pad64, \
            sm_scale_log2e, aligned_v)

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
    m.def("sm75_sage_attn_fwd", &sm75_sage_attn_fwd, "SM 7.5 SageAttention-1 fused forward pass");
}
