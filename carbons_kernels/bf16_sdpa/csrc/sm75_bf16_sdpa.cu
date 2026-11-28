// SM 7.5 (Turing) micro-scaled BF16 Flash/Tiled SDPA & Fused Transformer Primitives
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <tuple>

namespace {

struct alignas(16) Bf16Vec8 {
    uint16_t u[8];
};

struct alignas(16) HalfVec8 {
    uint16_t u[8];
};

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t raw) {
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<uint16_t*>(&b);
}

__device__ __forceinline__ float exp2_clamped(int exp_unbiased) {
    int e = exp_unbiased < -126 ? -126 : (exp_unbiased > 126 ? 126 : exp_unbiased);
    uint32_t bits = static_cast<uint32_t>(127 + e) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ int compute_vec_shift(uint16_t max_abs_bits) {
    if (max_abs_bits == 0u) {
        return 0;
    }
    int biased = static_cast<int>(max_abs_bits >> 7);
    int e_unbiased = (biased == 0) ? -126 : (biased - 127);
    int shift = e_unbiased - 14;
    return shift < -126 ? -126 : (shift > 113 ? 113 : shift);
}

__device__ __forceinline__ int compute_f32_shift(float max_abs_val) {
    uint32_t bits = __float_as_uint(max_abs_val) & 0x7FFFFFFFu;
    if (bits == 0u) {
        return 0;
    }
    int biased = static_cast<int>(bits >> 23);
    int e_unbiased = (biased == 0) ? -126 : (biased - 127);
    int shift = e_unbiased - 14;
    return shift < -126 ? -126 : (shift > 113 ? 113 : shift);
}

__device__ __forceinline__ int compute_f32_headroom_shift(float max_abs_val) {
    uint32_t bits = __float_as_uint(max_abs_val) & 0x7FFFFFFFu;
    if (bits == 0u) {
        return 0;
    }
    int biased = static_cast<int>(bits >> 23);
    int e_unbiased = (biased == 0) ? -126 : (biased - 127);
    int shift = e_unbiased - 8;
    return shift < -126 ? -126 : (shift > 119 ? 119 : shift);
}

__device__ __forceinline__ uint16_t vec8_max_abs(const Bf16Vec8& v) {
    uint16_t m0 = max(static_cast<uint16_t>(v.u[0] & 0x7FFFu), static_cast<uint16_t>(v.u[1] & 0x7FFFu));
    uint16_t m1 = max(static_cast<uint16_t>(v.u[2] & 0x7FFFu), static_cast<uint16_t>(v.u[3] & 0x7FFFu));
    uint16_t m2 = max(static_cast<uint16_t>(v.u[4] & 0x7FFFu), static_cast<uint16_t>(v.u[5] & 0x7FFFu));
    uint16_t m3 = max(static_cast<uint16_t>(v.u[6] & 0x7FFFu), static_cast<uint16_t>(v.u[7] & 0x7FFFu));
    return max(max(m0, m1), max(m2, m3));
}

__device__ __forceinline__ uint4 convert_vec8_scaled(const Bf16Vec8& v, float inv_scale) {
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

__device__ __forceinline__ Bf16Vec8 pack_f32x8_to_bf16(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7) {
    __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(v2, v3);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(v4, v5);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(v6, v7);
    uint4 raw;
    raw.x = *reinterpret_cast<uint32_t*>(&b0);
    raw.y = *reinterpret_cast<uint32_t*>(&b1);
    raw.z = *reinterpret_cast<uint32_t*>(&b2);
    raw.w = *reinterpret_cast<uint32_t*>(&b3);
    Bf16Vec8 out;
    *reinterpret_cast<uint4*>(&out) = raw;
    return out;
}

// Bank-conflict-free XOR swizzle for D in {64, 128} across STS.128, LDSM.x2/x4, and LDSM.x4.trans
template <int D>
__device__ __forceinline__ int swiz_hd_offset(int row, int col) {
    return row * D + (col ^ ((row & 7) << 3));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const half* smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r[0]), "=r"(r[1])
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const half* smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const half* smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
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

template <int D, int ROWS, int THREADS>
__device__ __forceinline__ void load_bf16_tile_microscaled(
    const uint16_t* __restrict__ head_base,
    int64_t stride_s,
    int seq_start,
    int max_seq,
    half* __restrict__ smem_tile,
    float* __restrict__ smem_scales,
    bool aligned16) {

    constexpr int VECS_PER_ROW = D / 8;
    constexpr int ROWS_PER_PASS = THREADS / VECS_PER_ROW;
    constexpr int PASSES = ROWS / ROWS_PER_PASS;

    const int tid = threadIdx.x;
    const int row_in_pass = tid / VECS_PER_ROW;
    const int vec_in_row = tid % VECS_PER_ROW;
    const int col = vec_in_row * 8;

    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int r = p * ROWS_PER_PASS + row_in_pass;
        const int g_seq = seq_start + r;
        Bf16Vec8 v{};
        if (g_seq < max_seq) {
            const uint16_t* row_ptr = head_base + static_cast<int64_t>(g_seq) * stride_s + col;
            if (aligned16) {
                *reinterpret_cast<uint4*>(&v) = *reinterpret_cast<const uint4*>(row_ptr);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    v.u[i] = row_ptr[i];
                }
            }
        }
        uint16_t m = vec8_max_abs(v);
        if constexpr (D == 128) {
            m = max(m, __shfl_xor_sync(0xffffffffu, m, 8));
        }
        m = max(m, __shfl_xor_sync(0xffffffffu, m, 4));
        m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
        m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));

        const int shift = compute_vec_shift(m);
        const float inv_s = exp2_clamped(-shift);
        const uint4 packed = convert_vec8_scaled(v, inv_s);
        *reinterpret_cast<uint4*>(smem_tile + swiz_hd_offset<D>(r, col)) = packed;
        if (vec_in_row == 0) {
            smem_scales[r] = (m == 0u) ? 0.0f : exp2_clamped(shift);
        }
    }
}

// ============================================================================
// 1. SM 7.5 Micro-Scaled BF16 FlashAttention-2 Forward Kernel (HMMA.1688.F32)
// ============================================================================
template <int D, int Bc, bool CAUSAL, bool RETURN_LSE>
__global__ __launch_bounds__(128) void sm75_bf16_flash_fwd_kernel(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ LSE,
    int64_t stride_qb, int64_t stride_qh, int64_t stride_qs,
    int64_t stride_kb, int64_t stride_kh, int64_t stride_ks,
    int64_t stride_vb, int64_t stride_vh, int64_t stride_vs,
    int H_q, int gqa_ratio, int S_q, int S_kv,
    float softmax_scale,
    bool aligned_q, bool aligned_k, bool aligned_v) {

    constexpr int Br = 64;
    constexpr int THREADS = 128;
    constexpr int D_TILES = D / 8;
    constexpr int D_GROUPS = D / 32;
    constexpr int N_BC = Bc / 8;
    constexpr int BC_GROUPS = Bc / 32;
    constexpr int SMEM_ROWS = (Br > Bc) ? Br : Bc;

    __shared__ alignas(16) half smem_buf[SMEM_ROWS * D];
    __shared__ float smem_sQ[Br];
    __shared__ float smem_sKV[Bc];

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

    if (max_valid_k < 0) {
        int64_t o_head_off = (static_cast<int64_t>(b) * H_q + h_q) * S_q * D;
        #pragma unroll
        for (int nd = 0; nd < D_TILES; ++nd) {
            int out_c0 = nd * 8 + tid_in_grp * 2;
            if (gq0 < S_q) {
                *reinterpret_cast<__nv_bfloat162*>(O + o_head_off + static_cast<int64_t>(gq0) * D + out_c0) =
                    __floats2bfloat162_rn(0.0f, 0.0f);
            }
            if (gq1 < S_q) {
                *reinterpret_cast<__nv_bfloat162*>(O + o_head_off + static_cast<int64_t>(gq1) * D + out_c0) =
                    __floats2bfloat162_rn(0.0f, 0.0f);
            }
        }
        if constexpr (RETURN_LSE) {
            if (tid_in_grp == 0) {
                int64_t lse_base = (static_cast<int64_t>(b) * H_q + h_q) * S_q;
                if (gq0 < S_q) LSE[lse_base + gq0] = -INFINITY;
                if (gq1 < S_q) LSE[lse_base + gq1] = -INFINITY;
            }
        }
        return;
    }

    const uint16_t* q_head = Q + static_cast<int64_t>(b) * stride_qb + static_cast<int64_t>(h_q) * stride_qh;
    const uint16_t* k_head = K + static_cast<int64_t>(b) * stride_kb + static_cast<int64_t>(h_kv) * stride_kh;
    const uint16_t* v_head = V + static_cast<int64_t>(b) * stride_vb + static_cast<int64_t>(h_kv) * stride_vh;

    // Load Q once into shared memory, micro-scale losslessly, then stage permanently in registers
    load_bf16_tile_microscaled<D, Br, THREADS>(
        q_head, stride_qs, q_start, S_q, smem_buf, smem_sQ, aligned_q);
    __syncthreads();

    uint32_t q_frag[D_TILES][2];
    #pragma unroll
    for (int kd = 0; kd < D_TILES; ++kd) {
        ldmatrix_x2(q_frag[kd], smem_buf + swiz_hd_offset<D>(warp_q + (lane & 15), kd * 8));
    }
    const float sq0 = smem_sQ[qr0] * softmax_scale;
    const float sq1 = smem_sQ[qr1] * softmax_scale;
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

    const int num_kv_tiles = (max_valid_k + Bc) / Bc;

    for (int kt = 0; kt < num_kv_tiles; ++kt) {
        const int kv_start = kt * Bc;

        // 1. Load K [Bc, D] into smem_buf with per-row 2^E micro-scaling
        load_bf16_tile_microscaled<D, Bc, THREADS>(
            k_head, stride_ks, kv_start, S_kv, smem_buf, smem_sKV, aligned_k);
        __syncthreads();

        // 2. Compute S = scale * Q @ K^T via HMMA.1688.F32
        float s_frag[N_BC][4];
        #pragma unroll
        for (int nb = 0; nb < N_BC; ++nb) {
            s_frag[nb][0] = 0.0f;
            s_frag[nb][1] = 0.0f;
            s_frag[nb][2] = 0.0f;
            s_frag[nb][3] = 0.0f;
        }

        #pragma unroll
        for (int kd = 0; kd < D_TILES; ++kd) {
            #pragma unroll
            for (int ng = 0; ng < BC_GROUPS; ++ng) {
                uint32_t k_frag[4];
                ldmatrix_x4(k_frag, smem_buf + swiz_hd_offset<D>(ng * 32 + lane, kd * 8));
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_m16n8k8_f32(
                        s_frag[ng * 4 + ni],
                        q_frag[kd][0], q_frag[kd][1],
                        k_frag[ni],
                        s_frag[ng * 4 + ni]);
                }
            }
        }

        const bool check_bounds = CAUSAL || (kv_start + Bc > S_kv);
        #pragma unroll
        for (int nb = 0; nb < N_BC; ++nb) {
            const int kc0 = nb * 8 + tid_in_grp * 2;
            const int kc1 = kc0 + 1;
            const float sk0 = smem_sKV[kc0];
            const float sk1 = smem_sKV[kc1];
            s_frag[nb][0] *= (sq0 * sk0);
            s_frag[nb][1] *= (sq0 * sk1);
            s_frag[nb][2] *= (sq1 * sk0);
            s_frag[nb][3] *= (sq1 * sk1);

            if (check_bounds) {
                const int gk0 = kv_start + kc0;
                const int gk1 = kv_start + kc1;
                if (gk0 >= S_kv || (CAUSAL && gk0 > gq0)) s_frag[nb][0] = -INFINITY;
                if (gk1 >= S_kv || (CAUSAL && gk1 > gq0)) s_frag[nb][1] = -INFINITY;
                if (gk0 >= S_kv || (CAUSAL && gk0 > gq1)) s_frag[nb][2] = -INFINITY;
                if (gk1 >= S_kv || (CAUSAL && gk1 > gq1)) s_frag[nb][3] = -INFINITY;
            }
        }
        __syncthreads();

        // 3. Load V [Bc, D] into smem_buf with per-row 2^E micro-scaling
        load_bf16_tile_microscaled<D, Bc, THREADS>(
            v_head, stride_vs, kv_start, S_kv, smem_buf, smem_sKV, aligned_v);
        __syncthreads();

        // 4. Online softmax + exact row-factored W = P * sV micro-scaling in registers
        float m_blk0 = -INFINITY;
        float m_blk1 = -INFINITY;
        #pragma unroll
        for (int nb = 0; nb < N_BC; ++nb) {
            m_blk0 = fmaxf(m_blk0, fmaxf(s_frag[nb][0], s_frag[nb][1]));
            m_blk1 = fmaxf(m_blk1, fmaxf(s_frag[nb][2], s_frag[nb][3]));
        }
        m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffffu, m_blk0, 1));
        m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffffu, m_blk0, 2));
        m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffffu, m_blk1, 1));
        m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffffu, m_blk1, 2));

        const float m_new0 = fmaxf(m_row0, m_blk0);
        const float m_new1 = fmaxf(m_row1, m_blk1);
        const float alpha0 = (m_row0 == -INFINITY) ? 0.0f : __expf(m_row0 - m_new0);
        const float alpha1 = (m_row1 == -INFINITY) ? 0.0f : __expf(m_row1 - m_new1);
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
        float w_max0 = 0.0f;
        float w_max1 = 0.0f;

        #pragma unroll
        for (int nb = 0; nb < N_BC; ++nb) {
            const int kc0 = nb * 8 + tid_in_grp * 2;
            const float sv0 = smem_sKV[kc0];
            const float sv1 = smem_sKV[kc0 + 1];

            const float p0 = (s_frag[nb][0] == -INFINITY || m_new0 == -INFINITY) ? 0.0f : __expf(s_frag[nb][0] - m_new0);
            const float p1 = (s_frag[nb][1] == -INFINITY || m_new0 == -INFINITY) ? 0.0f : __expf(s_frag[nb][1] - m_new0);
            const float p2 = (s_frag[nb][2] == -INFINITY || m_new1 == -INFINITY) ? 0.0f : __expf(s_frag[nb][2] - m_new1);
            const float p3 = (s_frag[nb][3] == -INFINITY || m_new1 == -INFINITY) ? 0.0f : __expf(s_frag[nb][3] - m_new1);

            l_blk0 += (p0 + p1);
            l_blk1 += (p2 + p3);

            const float w0 = p0 * sv0;
            const float w1 = p1 * sv1;
            const float w2 = p2 * sv0;
            const float w3 = p3 * sv1;

            s_frag[nb][0] = w0;
            s_frag[nb][1] = w1;
            s_frag[nb][2] = w2;
            s_frag[nb][3] = w3;

            w_max0 = fmaxf(w_max0, fmaxf(w0, w1));
            w_max1 = fmaxf(w_max1, fmaxf(w2, w3));
        }

        l_blk0 += __shfl_xor_sync(0xffffffffu, l_blk0, 1);
        l_blk0 += __shfl_xor_sync(0xffffffffu, l_blk0, 2);
        l_blk1 += __shfl_xor_sync(0xffffffffu, l_blk1, 1);
        l_blk1 += __shfl_xor_sync(0xffffffffu, l_blk1, 2);
        l_row0 = fmaf(l_row0, alpha0, l_blk0);
        l_row1 = fmaf(l_row1, alpha1, l_blk1);

        w_max0 = fmaxf(w_max0, __shfl_xor_sync(0xffffffffu, w_max0, 1));
        w_max0 = fmaxf(w_max0, __shfl_xor_sync(0xffffffffu, w_max0, 2));
        w_max1 = fmaxf(w_max1, __shfl_xor_sync(0xffffffffu, w_max1, 1));
        w_max1 = fmaxf(w_max1, __shfl_xor_sync(0xffffffffu, w_max1, 2));

        const int sw_shift0 = compute_f32_shift(w_max0);
        const int sw_shift1 = compute_f32_shift(w_max1);
        const float inv_sw0 = exp2_clamped(-sw_shift0);
        const float inv_sw1 = exp2_clamped(-sw_shift1);
        const float sw0 = (w_max0 == 0.0f) ? 0.0f : exp2_clamped(sw_shift0);
        const float sw1 = (w_max1 == 0.0f) ? 0.0f : exp2_clamped(sw_shift1);

        uint32_t w_frag[N_BC][2];
        #pragma unroll
        for (int nb = 0; nb < N_BC; ++nb) {
            __half2 h0 = __floats2half2_rn(s_frag[nb][0] * inv_sw0, s_frag[nb][1] * inv_sw0);
            __half2 h1 = __floats2half2_rn(s_frag[nb][2] * inv_sw1, s_frag[nb][3] * inv_sw1);
            w_frag[nb][0] = *reinterpret_cast<uint32_t*>(&h0);
            w_frag[nb][1] = *reinterpret_cast<uint32_t*>(&h1);
        }

        // 5. Compute O += sw * (W_hat @ V_hat) via LDSM.trans + HMMA.1688.F32
        #pragma unroll
        for (int dg = 0; dg < D_GROUPS; ++dg) {
            float pv_tmp[4][4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                pv_tmp[ni][0] = 0.0f;
                pv_tmp[ni][1] = 0.0f;
                pv_tmp[ni][2] = 0.0f;
                pv_tmp[ni][3] = 0.0f;
            }
            #pragma unroll
            for (int nb = 0; nb < N_BC; ++nb) {
                uint32_t v_frag[4];
                ldmatrix_x4_trans(v_frag, smem_buf + swiz_hd_offset<D>(nb * 8 + sub_k, dg * 32 + sub_m * 8));
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_m16n8k8_f32(pv_tmp[ni], w_frag[nb][0], w_frag[nb][1], v_frag[ni], pv_tmp[ni]);
                }
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int nd = dg * 4 + ni;
                o_acc[nd][0] = fmaf(pv_tmp[ni][0], sw0, o_acc[nd][0]);
                o_acc[nd][1] = fmaf(pv_tmp[ni][1], sw0, o_acc[nd][1]);
                o_acc[nd][2] = fmaf(pv_tmp[ni][2], sw1, o_acc[nd][2]);
                o_acc[nd][3] = fmaf(pv_tmp[ni][3], sw1, o_acc[nd][3]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    const int64_t o_head_off = (static_cast<int64_t>(b) * H_q + h_q) * S_q * D;

    #pragma unroll
    for (int nd = 0; nd < D_TILES; ++nd) {
        const int out_c0 = nd * 8 + tid_in_grp * 2;
        if (gq0 < S_q) {
            *reinterpret_cast<__nv_bfloat162*>(O + o_head_off + static_cast<int64_t>(gq0) * D + out_c0) =
                __floats2bfloat162_rn(o_acc[nd][0] * inv_l0, o_acc[nd][1] * inv_l0);
        }
        if (gq1 < S_q) {
            *reinterpret_cast<__nv_bfloat162*>(O + o_head_off + static_cast<int64_t>(gq1) * D + out_c0) =
                __floats2bfloat162_rn(o_acc[nd][2] * inv_l1, o_acc[nd][3] * inv_l1);
        }
    }

    if constexpr (RETURN_LSE) {
        if (tid_in_grp == 0) {
            const int64_t lse_base = (static_cast<int64_t>(b) * H_q + h_q) * S_q;
            if (gq0 < S_q) LSE[lse_base + gq0] = (l_row0 > 0.0f) ? (m_row0 + logf(l_row0)) : -INFINITY;
            if (gq1 < S_q) LSE[lse_base + gq1] = (l_row1 > 0.0f) ? (m_row1 + logf(l_row1)) : -INFINITY;
        }
    }
}

// ============================================================================
// 2. SM 7.5 Micro-Scaled BF16 FlashAttention-2 Backward Kernels (HMMA.1688.F32)
// ============================================================================
template <int D>
__global__ __launch_bounds__(256) void flash_bwd_preprocess_delta_kernel(
    const uint16_t* __restrict__ O,
    const uint16_t* __restrict__ dO,
    float* __restrict__ Delta,
    int64_t stride_dob, int64_t stride_doh, int64_t stride_dos,
    int H_q, int S_q, int total_rows, bool aligned_do) {

    const int row_idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row_idx >= total_rows) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const int s = row_idx % S_q;
    const int bh = row_idx / S_q;
    const int h_q = bh % H_q;
    const int b = bh / H_q;

    const uint16_t* o_row = O + static_cast<int64_t>(row_idx) * D;
    const uint16_t* do_row = dO + static_cast<int64_t>(b) * stride_dob +
                             static_cast<int64_t>(h_q) * stride_doh +
                             static_cast<int64_t>(s) * stride_dos;

    float acc = 0.0f;
    if constexpr (D == 64) {
        if (lane < 8) {
            const int col = lane * 8;
            Bf16Vec8 vo = *reinterpret_cast<const Bf16Vec8*>(o_row + col);
            Bf16Vec8 vdo{};
            if (aligned_do) {
                vdo = *reinterpret_cast<const Bf16Vec8*>(do_row + col);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) vdo.u[i] = do_row[col + i];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc = fmaf(bf16_bits_to_f32(vo.u[i]), bf16_bits_to_f32(vdo.u[i]), acc);
            }
        }
    } else {
        if (lane < 16) {
            const int col = lane * 8;
            Bf16Vec8 vo = *reinterpret_cast<const Bf16Vec8*>(o_row + col);
            Bf16Vec8 vdo{};
            if (aligned_do) {
                vdo = *reinterpret_cast<const Bf16Vec8*>(do_row + col);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) vdo.u[i] = do_row[col + i];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc = fmaf(bf16_bits_to_f32(vo.u[i]), bf16_bits_to_f32(vdo.u[i]), acc);
            }
        }
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, mask);
    }
    if (lane == 0) {
        Delta[row_idx] = acc;
    }
}

template <int D, bool CAUSAL>
__global__ __launch_bounds__(128) void sm75_bf16_flash_bwd_dq_kernel(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    const uint16_t* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
    __nv_bfloat16* __restrict__ dQ,
    int64_t stride_qb, int64_t stride_qh, int64_t stride_qs,
    int64_t stride_kb, int64_t stride_kh, int64_t stride_ks,
    int64_t stride_vb, int64_t stride_vh, int64_t stride_vs,
    int64_t stride_dob, int64_t stride_doh, int64_t stride_dos,
    int H_q, int gqa_ratio, int S_q, int S_kv,
    float softmax_scale,
    bool aligned_q, bool aligned_k, bool aligned_v, bool aligned_do) {

    constexpr int Br = 64;
    constexpr int Bc = 32;
    constexpr int THREADS = 128;
    constexpr int D_TILES = D / 8;
    constexpr int D_GROUPS = D / 32;
    constexpr int N_BC = Bc / 8; // 4

    __shared__ alignas(16) half smem_Q[Br * D];
    __shared__ alignas(16) half smem_dO[Br * D];
    __shared__ alignas(16) half smem_KV[Bc * D];
    __shared__ float smem_sQ[Br];
    __shared__ float smem_sdO[Br];
    __shared__ float smem_sKV[Bc];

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

    if (max_valid_k < 0) {
        const int64_t dq_head_off = (static_cast<int64_t>(b) * H_q + h_q) * S_q * D;
        #pragma unroll
        for (int nd = 0; nd < D_TILES; ++nd) {
            int out_c0 = nd * 8 + tid_in_grp * 2;
            if (gq0 < S_q) {
                *reinterpret_cast<__nv_bfloat162*>(dQ + dq_head_off + static_cast<int64_t>(gq0) * D + out_c0) =
                    __floats2bfloat162_rn(0.0f, 0.0f);
            }
            if (gq1 < S_q) {
                *reinterpret_cast<__nv_bfloat162*>(dQ + dq_head_off + static_cast<int64_t>(gq1) * D + out_c0) =
                    __floats2bfloat162_rn(0.0f, 0.0f);
            }
        }
        return;
    }

    const uint16_t* q_head = Q + static_cast<int64_t>(b) * stride_qb + static_cast<int64_t>(h_q) * stride_qh;
    const uint16_t* k_head = K + static_cast<int64_t>(b) * stride_kb + static_cast<int64_t>(h_kv) * stride_kh;
    const uint16_t* v_head = V + static_cast<int64_t>(b) * stride_vb + static_cast<int64_t>(h_kv) * stride_vh;
    const uint16_t* do_head = dO + static_cast<int64_t>(b) * stride_dob + static_cast<int64_t>(h_q) * stride_doh;
    const int64_t lse_base = (static_cast<int64_t>(b) * H_q + h_q) * S_q;

    load_bf16_tile_microscaled<D, Br, THREADS>(
        q_head, stride_qs, q_start, S_q, smem_Q, smem_sQ, aligned_q);
    load_bf16_tile_microscaled<D, Br, THREADS>(
        do_head, stride_dos, q_start, S_q, smem_dO, smem_sdO, aligned_do);
    __syncthreads();

    const float sq0 = smem_sQ[qr0] * softmax_scale;
    const float sq1 = smem_sQ[qr1] * softmax_scale;
    const float sdo0 = smem_sdO[qr0];
    const float sdo1 = smem_sdO[qr1];
    const float lse0 = (gq0 < S_q) ? LSE[lse_base + gq0] : -INFINITY;
    const float lse1 = (gq1 < S_q) ? LSE[lse_base + gq1] : -INFINITY;
    const float delta0 = (gq0 < S_q) ? Delta[lse_base + gq0] : 0.0f;
    const float delta1 = (gq1 < S_q) ? Delta[lse_base + gq1] : 0.0f;

    float dq_acc[D_TILES][4];
    #pragma unroll
    for (int nd = 0; nd < D_TILES; ++nd) {
        dq_acc[nd][0] = 0.0f;
        dq_acc[nd][1] = 0.0f;
        dq_acc[nd][2] = 0.0f;
        dq_acc[nd][3] = 0.0f;
    }

    const int num_kv_tiles = (max_valid_k + Bc) / Bc;

    for (int kt = 0; kt < num_kv_tiles; ++kt) {
        const int kv_start = kt * Bc;

        // 1. Load V [Bc, D] into smem_KV and compute dP = dO @ V^T
        load_bf16_tile_microscaled<D, Bc, THREADS>(
            v_head, stride_vs, kv_start, S_kv, smem_KV, smem_sKV, aligned_v);
        __syncthreads();

        float dp_frag[N_BC][4];
        #pragma unroll
        for (int nb = 0; nb < N_BC; ++nb) {
            dp_frag[nb][0] = 0.0f; dp_frag[nb][1] = 0.0f; dp_frag[nb][2] = 0.0f; dp_frag[nb][3] = 0.0f;
        }
        #pragma unroll
        for (int kd = 0; kd < D_TILES; ++kd) {
            uint32_t do_a[2];
            uint32_t v_b[4];
            ldmatrix_x2(do_a, smem_dO + swiz_hd_offset<D>(warp_q + (lane & 15), kd * 8));
            ldmatrix_x4(v_b, smem_KV + swiz_hd_offset<D>(lane, kd * 8));
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                mma_m16n8k8_f32(dp_frag[ni], do_a[0], do_a[1], v_b[ni], dp_frag[ni]);
            }
        }
        #pragma unroll
        for (int nb = 0; nb < N_BC; ++nb) {
            const int kc0 = nb * 8 + tid_in_grp * 2;
            const float sv0 = smem_sKV[kc0];
            const float sv1 = smem_sKV[kc0 + 1];
            dp_frag[nb][0] *= (sdo0 * sv0);
            dp_frag[nb][1] *= (sdo0 * sv1);
            dp_frag[nb][2] *= (sdo1 * sv0);
            dp_frag[nb][3] *= (sdo1 * sv1);
        }
        __syncthreads();

        // 2. Load K [Bc, D] into smem_KV, compute S = Q @ K^T, dS, and dQ += dS @ K
        load_bf16_tile_microscaled<D, Bc, THREADS>(
            k_head, stride_ks, kv_start, S_kv, smem_KV, smem_sKV, aligned_k);
        __syncthreads();

        float s_frag[N_BC][4];
        #pragma unroll
        for (int nb = 0; nb < N_BC; ++nb) {
            s_frag[nb][0] = 0.0f; s_frag[nb][1] = 0.0f; s_frag[nb][2] = 0.0f; s_frag[nb][3] = 0.0f;
        }
        #pragma unroll
        for (int kd = 0; kd < D_TILES; ++kd) {
            uint32_t q_a[2];
            uint32_t k_b[4];
            ldmatrix_x2(q_a, smem_Q + swiz_hd_offset<D>(warp_q + (lane & 15), kd * 8));
            ldmatrix_x4(k_b, smem_KV + swiz_hd_offset<D>(lane, kd * 8));
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                mma_m16n8k8_f32(s_frag[ni], q_a[0], q_a[1], k_b[ni], s_frag[ni]);
            }
        }

        float u_max0 = 0.0f;
        float u_max1 = 0.0f;
        const bool check_bounds = CAUSAL || (kv_start + Bc > S_kv);

        #pragma unroll
        for (int nb = 0; nb < N_BC; ++nb) {
            const int kc0 = nb * 8 + tid_in_grp * 2;
            const int kc1 = kc0 + 1;
            const float sk0 = smem_sKV[kc0];
            const float sk1 = smem_sKV[kc1];

            float s0 = s_frag[nb][0] * (sq0 * sk0);
            float s1 = s_frag[nb][1] * (sq0 * sk1);
            float s2 = s_frag[nb][2] * (sq1 * sk0);
            float s3 = s_frag[nb][3] * (sq1 * sk1);

            if (check_bounds) {
                const int gk0 = kv_start + kc0;
                const int gk1 = kv_start + kc1;
                if (gk0 >= S_kv || (CAUSAL && gk0 > gq0)) s0 = -INFINITY;
                if (gk1 >= S_kv || (CAUSAL && gk1 > gq0)) s1 = -INFINITY;
                if (gk0 >= S_kv || (CAUSAL && gk0 > gq1)) s2 = -INFINITY;
                if (gk1 >= S_kv || (CAUSAL && gk1 > gq1)) s3 = -INFINITY;
            }

            const float p0 = (s0 == -INFINITY || lse0 == -INFINITY) ? 0.0f : __expf(s0 - lse0);
            const float p1 = (s1 == -INFINITY || lse0 == -INFINITY) ? 0.0f : __expf(s1 - lse0);
            const float p2 = (s2 == -INFINITY || lse1 == -INFINITY) ? 0.0f : __expf(s2 - lse1);
            const float p3 = (s3 == -INFINITY || lse1 == -INFINITY) ? 0.0f : __expf(s3 - lse1);

            const float u0 = (p0 * (dp_frag[nb][0] - delta0) * softmax_scale) * sk0;
            const float u1 = (p1 * (dp_frag[nb][1] - delta0) * softmax_scale) * sk1;
            const float u2 = (p2 * (dp_frag[nb][2] - delta1) * softmax_scale) * sk0;
            const float u3 = (p3 * (dp_frag[nb][3] - delta1) * softmax_scale) * sk1;

            s_frag[nb][0] = u0;
            s_frag[nb][1] = u1;
            s_frag[nb][2] = u2;
            s_frag[nb][3] = u3;

            u_max0 = fmaxf(u_max0, fmaxf(fabsf(u0), fabsf(u1)));
            u_max1 = fmaxf(u_max1, fmaxf(fabsf(u2), fabsf(u3)));
        }

        u_max0 = fmaxf(u_max0, __shfl_xor_sync(0xffffffffu, u_max0, 1));
        u_max0 = fmaxf(u_max0, __shfl_xor_sync(0xffffffffu, u_max0, 2));
        u_max1 = fmaxf(u_max1, __shfl_xor_sync(0xffffffffu, u_max1, 1));
        u_max1 = fmaxf(u_max1, __shfl_xor_sync(0xffffffffu, u_max1, 2));

        const int su_shift0 = compute_f32_shift(u_max0);
        const int su_shift1 = compute_f32_shift(u_max1);
        const float inv_su0 = exp2_clamped(-su_shift0);
        const float inv_su1 = exp2_clamped(-su_shift1);
        const float su0 = (u_max0 == 0.0f) ? 0.0f : exp2_clamped(su_shift0);
        const float su1 = (u_max1 == 0.0f) ? 0.0f : exp2_clamped(su_shift1);

        uint32_t ds_frag[N_BC][2];
        #pragma unroll
        for (int nb = 0; nb < N_BC; ++nb) {
            __half2 h0 = __floats2half2_rn(s_frag[nb][0] * inv_su0, s_frag[nb][1] * inv_su0);
            __half2 h1 = __floats2half2_rn(s_frag[nb][2] * inv_su1, s_frag[nb][3] * inv_su1);
            ds_frag[nb][0] = *reinterpret_cast<uint32_t*>(&h0);
            ds_frag[nb][1] = *reinterpret_cast<uint32_t*>(&h1);
        }

        #pragma unroll
        for (int dg = 0; dg < D_GROUPS; ++dg) {
            float dq_tmp[4][4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                dq_tmp[ni][0] = 0.0f; dq_tmp[ni][1] = 0.0f; dq_tmp[ni][2] = 0.0f; dq_tmp[ni][3] = 0.0f;
            }
            #pragma unroll
            for (int nb = 0; nb < N_BC; ++nb) {
                uint32_t kt_frag[4];
                ldmatrix_x4_trans(kt_frag, smem_KV + swiz_hd_offset<D>(nb * 8 + sub_k, dg * 32 + sub_m * 8));
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_m16n8k8_f32(dq_tmp[ni], ds_frag[nb][0], ds_frag[nb][1], kt_frag[ni], dq_tmp[ni]);
                }
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int nd = dg * 4 + ni;
                dq_acc[nd][0] = fmaf(dq_tmp[ni][0], su0, dq_acc[nd][0]);
                dq_acc[nd][1] = fmaf(dq_tmp[ni][1], su0, dq_acc[nd][1]);
                dq_acc[nd][2] = fmaf(dq_tmp[ni][2], su1, dq_acc[nd][2]);
                dq_acc[nd][3] = fmaf(dq_tmp[ni][3], su1, dq_acc[nd][3]);
            }
        }
        __syncthreads();
    }

    const int64_t dq_head_off = (static_cast<int64_t>(b) * H_q + h_q) * S_q * D;
    #pragma unroll
    for (int nd = 0; nd < D_TILES; ++nd) {
        const int out_c0 = nd * 8 + tid_in_grp * 2;
        if (gq0 < S_q) {
            *reinterpret_cast<__nv_bfloat162*>(dQ + dq_head_off + static_cast<int64_t>(gq0) * D + out_c0) =
                __floats2bfloat162_rn(dq_acc[nd][0], dq_acc[nd][1]);
        }
        if (gq1 < S_q) {
            *reinterpret_cast<__nv_bfloat162*>(dQ + dq_head_off + static_cast<int64_t>(gq1) * D + out_c0) =
                __floats2bfloat162_rn(dq_acc[nd][2], dq_acc[nd][3]);
        }
    }
}

template <int D, bool CAUSAL>
__global__ __launch_bounds__(128) void sm75_bf16_flash_bwd_dkdv_kernel(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    const uint16_t* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    int64_t stride_qb, int64_t stride_qh, int64_t stride_qs,
    int64_t stride_kb, int64_t stride_kh, int64_t stride_ks,
    int64_t stride_vb, int64_t stride_vh, int64_t stride_vs,
    int64_t stride_dob, int64_t stride_doh, int64_t stride_dos,
    int H_q, int H_kv, int gqa_ratio, int S_q, int S_kv,
    float softmax_scale,
    bool aligned_q, bool aligned_k, bool aligned_v, bool aligned_do) {

    // Warp-specialized Bc=32: warps 0..1 compute dV [32, D], warps 2..3 compute dK [32, D]
    constexpr int Bc = 32;
    constexpr int Br = 32;
    constexpr int THREADS = 128;
    constexpr int D_TILES = D / 8;
    constexpr int D_GROUPS = D / 32;
    constexpr int N_BR = Br / 8; // 4

    __shared__ alignas(16) half smem_K[Bc * D];
    __shared__ alignas(16) half smem_V[Bc * D];
    __shared__ alignas(16) half smem_Q[Br * D];
    __shared__ alignas(16) half smem_dO[Br * D];
    __shared__ float smem_sK[Bc];
    __shared__ float smem_sV[Bc];
    __shared__ float smem_sQ[Br];
    __shared__ float smem_sdO[Br];
    __shared__ float smem_lse[Br];
    __shared__ float smem_delta[Br];

    const int h_kv = blockIdx.x;
    const int kv_block = blockIdx.y;
    const int b = blockIdx.z;
    const int kv_start = kv_block * Bc;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const bool is_dk_warp = (warp_id >= 2);
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int sub_m = lane >> 3;
    const int sub_k = lane & 7;

    const int warp_kv = (warp_id & 1) * 16;
    const int kr0 = warp_kv + group_id;
    const int kr1 = kr0 + 8;
    const int gk0 = kv_start + kr0;
    const int gk1 = kv_start + kr1;

    const uint16_t* k_head = K + static_cast<int64_t>(b) * stride_kb + static_cast<int64_t>(h_kv) * stride_kh;
    const uint16_t* v_head = V + static_cast<int64_t>(b) * stride_vb + static_cast<int64_t>(h_kv) * stride_vh;

    load_bf16_tile_microscaled<D, Bc, THREADS>(
        k_head, stride_ks, kv_start, S_kv, smem_K, smem_sK, aligned_k);
    load_bf16_tile_microscaled<D, Bc, THREADS>(
        v_head, stride_vs, kv_start, S_kv, smem_V, smem_sV, aligned_v);
    __syncthreads();

    const float sk0 = smem_sK[kr0] * softmax_scale;
    const float sk1 = smem_sK[kr1] * softmax_scale;
    const float sv0 = smem_sV[kr0];
    const float sv1 = smem_sV[kr1];

    float acc[D_TILES][4];
    #pragma unroll
    for (int nd = 0; nd < D_TILES; ++nd) {
        acc[nd][0] = 0.0f; acc[nd][1] = 0.0f; acc[nd][2] = 0.0f; acc[nd][3] = 0.0f;
    }

    const int num_q_tiles = (S_q + Br - 1) / Br;
    const int qt_start = CAUSAL ? kv_block : 0;

    for (int g = 0; g < gqa_ratio; ++g) {
        const int h_q = h_kv * gqa_ratio + g;
        const uint16_t* q_head = Q + static_cast<int64_t>(b) * stride_qb + static_cast<int64_t>(h_q) * stride_qh;
        const uint16_t* do_head = dO + static_cast<int64_t>(b) * stride_dob + static_cast<int64_t>(h_q) * stride_doh;
        const int64_t lse_base = (static_cast<int64_t>(b) * H_q + h_q) * S_q;

        for (int qt = qt_start; qt < num_q_tiles; ++qt) {
            const int q_start = qt * Br;

            load_bf16_tile_microscaled<D, Br, THREADS>(
                q_head, stride_qs, q_start, S_q, smem_Q, smem_sQ, aligned_q);
            load_bf16_tile_microscaled<D, Br, THREADS>(
                do_head, stride_dos, q_start, S_q, smem_dO, smem_sdO, aligned_do);
            if (tid < Br) {
                const int gq = q_start + tid;
                smem_lse[tid] = (gq < S_q) ? LSE[lse_base + gq] : -INFINITY;
                smem_delta[tid] = (gq < S_q) ? Delta[lse_base + gq] : 0.0f;
            }
            __syncthreads();

            float st_frag[N_BR][4];
            #pragma unroll
            for (int nb = 0; nb < N_BR; ++nb) {
                st_frag[nb][0] = 0.0f; st_frag[nb][1] = 0.0f; st_frag[nb][2] = 0.0f; st_frag[nb][3] = 0.0f;
            }

            #pragma unroll
            for (int kd = 0; kd < D_TILES; ++kd) {
                uint32_t k_a[2];
                uint32_t q_b[4];
                ldmatrix_x2(k_a, smem_K + swiz_hd_offset<D>(warp_kv + (lane & 15), kd * 8));
                ldmatrix_x4(q_b, smem_Q + swiz_hd_offset<D>(lane, kd * 8));
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_m16n8k8_f32(st_frag[ni], k_a[0], k_a[1], q_b[ni], st_frag[ni]);
                }
            }

            const bool check_bounds = CAUSAL || (kv_start + Bc > S_kv) || (q_start + Br > S_q);

            if (!is_dk_warp) {
                float w_max0 = 0.0f, w_max1 = 0.0f;
                #pragma unroll
                for (int nb = 0; nb < N_BR; ++nb) {
                    const int qc0 = nb * 8 + tid_in_grp * 2;
                    const int qc1 = qc0 + 1;
                    const float sq_c0 = smem_sQ[qc0];
                    const float sq_c1 = smem_sQ[qc1];
                    const float sdo_c0 = smem_sdO[qc0];
                    const float sdo_c1 = smem_sdO[qc1];
                    const float l0 = smem_lse[qc0];
                    const float l1 = smem_lse[qc1];

                    float s0 = st_frag[nb][0] * (sk0 * sq_c0);
                    float s1 = st_frag[nb][1] * (sk0 * sq_c1);
                    float s2 = st_frag[nb][2] * (sk1 * sq_c0);
                    float s3 = st_frag[nb][3] * (sk1 * sq_c1);

                    if (check_bounds) {
                        const int gq_c0 = q_start + qc0;
                        const int gq_c1 = q_start + qc1;
                        if (gk0 >= S_kv || gq_c0 >= S_q || (CAUSAL && gk0 > gq_c0)) s0 = -INFINITY;
                        if (gk0 >= S_kv || gq_c1 >= S_q || (CAUSAL && gk0 > gq_c1)) s1 = -INFINITY;
                        if (gk1 >= S_kv || gq_c0 >= S_q || (CAUSAL && gk1 > gq_c0)) s2 = -INFINITY;
                        if (gk1 >= S_kv || gq_c1 >= S_q || (CAUSAL && gk1 > gq_c1)) s3 = -INFINITY;
                    }

                    const float p0 = (s0 == -INFINITY || l0 == -INFINITY) ? 0.0f : __expf(s0 - l0);
                    const float p1 = (s1 == -INFINITY || l1 == -INFINITY) ? 0.0f : __expf(s1 - l1);
                    const float p2 = (s2 == -INFINITY || l0 == -INFINITY) ? 0.0f : __expf(s2 - l0);
                    const float p3 = (s3 == -INFINITY || l1 == -INFINITY) ? 0.0f : __expf(s3 - l1);

                    const float wv0 = p0 * sdo_c0;
                    const float wv1 = p1 * sdo_c1;
                    const float wv2 = p2 * sdo_c0;
                    const float wv3 = p3 * sdo_c1;
                    st_frag[nb][0] = wv0; st_frag[nb][1] = wv1; st_frag[nb][2] = wv2; st_frag[nb][3] = wv3;
                    w_max0 = fmaxf(w_max0, fmaxf(wv0, wv1));
                    w_max1 = fmaxf(w_max1, fmaxf(wv2, wv3));
                }

                w_max0 = fmaxf(w_max0, __shfl_xor_sync(0xffffffffu, w_max0, 1));
                w_max0 = fmaxf(w_max0, __shfl_xor_sync(0xffffffffu, w_max0, 2));
                w_max1 = fmaxf(w_max1, __shfl_xor_sync(0xffffffffu, w_max1, 1));
                w_max1 = fmaxf(w_max1, __shfl_xor_sync(0xffffffffu, w_max1, 2));

                const int sw_sh0 = compute_f32_shift(w_max0);
                const int sw_sh1 = compute_f32_shift(w_max1);
                const float inv_sw0 = exp2_clamped(-sw_sh0);
                const float inv_sw1 = exp2_clamped(-sw_sh1);
                const float sw0 = (w_max0 == 0.0f) ? 0.0f : exp2_clamped(sw_sh0);
                const float sw1 = (w_max1 == 0.0f) ? 0.0f : exp2_clamped(sw_sh1);

                uint32_t w_frag[N_BR][2];
                #pragma unroll
                for (int nb = 0; nb < N_BR; ++nb) {
                    __half2 hv0 = __floats2half2_rn(st_frag[nb][0] * inv_sw0, st_frag[nb][1] * inv_sw0);
                    __half2 hv1 = __floats2half2_rn(st_frag[nb][2] * inv_sw1, st_frag[nb][3] * inv_sw1);
                    w_frag[nb][0] = *reinterpret_cast<uint32_t*>(&hv0);
                    w_frag[nb][1] = *reinterpret_cast<uint32_t*>(&hv1);
                }

                #pragma unroll
                for (int dg = 0; dg < D_GROUPS; ++dg) {
                    float tmp[4][4];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        tmp[ni][0] = 0.0f; tmp[ni][1] = 0.0f; tmp[ni][2] = 0.0f; tmp[ni][3] = 0.0f;
                    }
                    #pragma unroll
                    for (int nb = 0; nb < N_BR; ++nb) {
                        uint32_t do_t[4];
                        ldmatrix_x4_trans(do_t, smem_dO + swiz_hd_offset<D>(nb * 8 + sub_k, dg * 32 + sub_m * 8));
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            mma_m16n8k8_f32(tmp[ni], w_frag[nb][0], w_frag[nb][1], do_t[ni], tmp[ni]);
                        }
                    }
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int nd = dg * 4 + ni;
                        acc[nd][0] = fmaf(tmp[ni][0], sw0, acc[nd][0]);
                        acc[nd][1] = fmaf(tmp[ni][1], sw0, acc[nd][1]);
                        acc[nd][2] = fmaf(tmp[ni][2], sw1, acc[nd][2]);
                        acc[nd][3] = fmaf(tmp[ni][3], sw1, acc[nd][3]);
                    }
                }
            } else {
                float dpt_frag[N_BR][4];
                #pragma unroll
                for (int nb = 0; nb < N_BR; ++nb) {
                    dpt_frag[nb][0] = 0.0f; dpt_frag[nb][1] = 0.0f; dpt_frag[nb][2] = 0.0f; dpt_frag[nb][3] = 0.0f;
                }
                #pragma unroll
                for (int kd = 0; kd < D_TILES; ++kd) {
                    uint32_t v_a[2];
                    uint32_t do_b[4];
                    ldmatrix_x2(v_a, smem_V + swiz_hd_offset<D>(warp_kv + (lane & 15), kd * 8));
                    ldmatrix_x4(do_b, smem_dO + swiz_hd_offset<D>(lane, kd * 8));
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mma_m16n8k8_f32(dpt_frag[ni], v_a[0], v_a[1], do_b[ni], dpt_frag[ni]);
                    }
                }

                float w_max0 = 0.0f, w_max1 = 0.0f;
                #pragma unroll
                for (int nb = 0; nb < N_BR; ++nb) {
                    const int qc0 = nb * 8 + tid_in_grp * 2;
                    const int qc1 = qc0 + 1;
                    const float sq_c0 = smem_sQ[qc0];
                    const float sq_c1 = smem_sQ[qc1];
                    const float sdo_c0 = smem_sdO[qc0];
                    const float sdo_c1 = smem_sdO[qc1];
                    const float l0 = smem_lse[qc0];
                    const float l1 = smem_lse[qc1];
                    const float d0 = smem_delta[qc0];
                    const float d1 = smem_delta[qc1];

                    float s0 = st_frag[nb][0] * (sk0 * sq_c0);
                    float s1 = st_frag[nb][1] * (sk0 * sq_c1);
                    float s2 = st_frag[nb][2] * (sk1 * sq_c0);
                    float s3 = st_frag[nb][3] * (sk1 * sq_c1);

                    if (check_bounds) {
                        const int gq_c0 = q_start + qc0;
                        const int gq_c1 = q_start + qc1;
                        if (gk0 >= S_kv || gq_c0 >= S_q || (CAUSAL && gk0 > gq_c0)) s0 = -INFINITY;
                        if (gk0 >= S_kv || gq_c1 >= S_q || (CAUSAL && gk0 > gq_c1)) s1 = -INFINITY;
                        if (gk1 >= S_kv || gq_c0 >= S_q || (CAUSAL && gk1 > gq_c0)) s2 = -INFINITY;
                        if (gk1 >= S_kv || gq_c1 >= S_q || (CAUSAL && gk1 > gq_c1)) s3 = -INFINITY;
                    }

                    const float p0 = (s0 == -INFINITY || l0 == -INFINITY) ? 0.0f : __expf(s0 - l0);
                    const float p1 = (s1 == -INFINITY || l1 == -INFINITY) ? 0.0f : __expf(s1 - l1);
                    const float p2 = (s2 == -INFINITY || l0 == -INFINITY) ? 0.0f : __expf(s2 - l0);
                    const float p3 = (s3 == -INFINITY || l1 == -INFINITY) ? 0.0f : __expf(s3 - l1);

                    const float dp0 = dpt_frag[nb][0] * (sv0 * sdo_c0);
                    const float dp1 = dpt_frag[nb][1] * (sv0 * sdo_c1);
                    const float dp2 = dpt_frag[nb][2] * (sv1 * sdo_c0);
                    const float dp3 = dpt_frag[nb][3] * (sv1 * sdo_c1);

                    const float wk0 = (p0 * (dp0 - d0) * softmax_scale) * sq_c0;
                    const float wk1 = (p1 * (dp1 - d1) * softmax_scale) * sq_c1;
                    const float wk2 = (p2 * (dp2 - d0) * softmax_scale) * sq_c0;
                    const float wk3 = (p3 * (dp3 - d1) * softmax_scale) * sq_c1;

                    st_frag[nb][0] = wk0; st_frag[nb][1] = wk1; st_frag[nb][2] = wk2; st_frag[nb][3] = wk3;
                    w_max0 = fmaxf(w_max0, fmaxf(fabsf(wk0), fabsf(wk1)));
                    w_max1 = fmaxf(w_max1, fmaxf(fabsf(wk2), fabsf(wk3)));
                }

                w_max0 = fmaxf(w_max0, __shfl_xor_sync(0xffffffffu, w_max0, 1));
                w_max0 = fmaxf(w_max0, __shfl_xor_sync(0xffffffffu, w_max0, 2));
                w_max1 = fmaxf(w_max1, __shfl_xor_sync(0xffffffffu, w_max1, 1));
                w_max1 = fmaxf(w_max1, __shfl_xor_sync(0xffffffffu, w_max1, 2));

                const int sw_sh0 = compute_f32_shift(w_max0);
                const int sw_sh1 = compute_f32_shift(w_max1);
                const float inv_sw0 = exp2_clamped(-sw_sh0);
                const float inv_sw1 = exp2_clamped(-sw_sh1);
                const float sw0 = (w_max0 == 0.0f) ? 0.0f : exp2_clamped(sw_sh0);
                const float sw1 = (w_max1 == 0.0f) ? 0.0f : exp2_clamped(sw_sh1);

                uint32_t w_frag[N_BR][2];
                #pragma unroll
                for (int nb = 0; nb < N_BR; ++nb) {
                    __half2 hk0 = __floats2half2_rn(st_frag[nb][0] * inv_sw0, st_frag[nb][1] * inv_sw0);
                    __half2 hk1 = __floats2half2_rn(st_frag[nb][2] * inv_sw1, st_frag[nb][3] * inv_sw1);
                    w_frag[nb][0] = *reinterpret_cast<uint32_t*>(&hk0);
                    w_frag[nb][1] = *reinterpret_cast<uint32_t*>(&hk1);
                }

                #pragma unroll
                for (int dg = 0; dg < D_GROUPS; ++dg) {
                    float tmp[4][4];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        tmp[ni][0] = 0.0f; tmp[ni][1] = 0.0f; tmp[ni][2] = 0.0f; tmp[ni][3] = 0.0f;
                    }
                    #pragma unroll
                    for (int nb = 0; nb < N_BR; ++nb) {
                        uint32_t q_t[4];
                        ldmatrix_x4_trans(q_t, smem_Q + swiz_hd_offset<D>(nb * 8 + sub_k, dg * 32 + sub_m * 8));
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            mma_m16n8k8_f32(tmp[ni], w_frag[nb][0], w_frag[nb][1], q_t[ni], tmp[ni]);
                        }
                    }
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int nd = dg * 4 + ni;
                        acc[nd][0] = fmaf(tmp[ni][0], sw0, acc[nd][0]);
                        acc[nd][1] = fmaf(tmp[ni][1], sw0, acc[nd][1]);
                        acc[nd][2] = fmaf(tmp[ni][2], sw1, acc[nd][2]);
                        acc[nd][3] = fmaf(tmp[ni][3], sw1, acc[nd][3]);
                    }
                }
            }
            __syncthreads();
        }
    }

    const int64_t dkv_head_off = (static_cast<int64_t>(b) * H_kv + h_kv) * S_kv * D;
    __nv_bfloat16* out_ptr = is_dk_warp ? dK : dV;
    #pragma unroll
    for (int nd = 0; nd < D_TILES; ++nd) {
        const int out_c0 = nd * 8 + tid_in_grp * 2;
        if (gk0 < S_kv) {
            *reinterpret_cast<__nv_bfloat162*>(out_ptr + dkv_head_off + static_cast<int64_t>(gk0) * D + out_c0) =
                __floats2bfloat162_rn(acc[nd][0], acc[nd][1]);
        }
        if (gk1 < S_kv) {
            *reinterpret_cast<__nv_bfloat162*>(out_ptr + dkv_head_off + static_cast<int64_t>(gk1) * D + out_c0) =
                __floats2bfloat162_rn(acc[nd][2], acc[nd][3]);
        }
    }
}

// ============================================================================
// 3. Per-Head / Per-Tensor 2^E Pack & Unpack Kernels (CUTLASS Baseline)
// ============================================================================
__global__ __launch_bounds__(256) void max_abs_bf16_reduce_kernel(
    const uint16_t* __restrict__ in_bf16,
    uint32_t* __restrict__ global_max_u32,
    int64_t numel) {

    __shared__ uint32_t warp_max[8];
    const int tid = threadIdx.x;
    const int64_t vec_n = numel >> 3;
    uint16_t m = 0u;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + tid;
         idx < vec_n;
         idx += static_cast<int64_t>(gridDim.x) * 256) {
        Bf16Vec8 v = *reinterpret_cast<const Bf16Vec8*>(in_bf16 + (idx << 3));
        m = max(m, vec8_max_abs(v));
    }
    if (blockIdx.x == 0) {
        for (int64_t tail = (vec_n << 3) + tid; tail < numel; tail += 256) {
            m = max(m, static_cast<uint16_t>(in_bf16[tail] & 0x7FFFu));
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
        uint32_t bm = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) bm = max(bm, warp_max[w]);
        if (bm > 0u) atomicMax(global_max_u32, bm);
    }
}

__global__ __launch_bounds__(256) void pack_bf16_to_fp16_from_max_kernel(
    const uint16_t* __restrict__ in_bf16,
    const uint32_t* __restrict__ max_u32,
    half* __restrict__ out_fp16,
    float* __restrict__ out_scale,
    int64_t numel) {

    const uint16_t m = static_cast<uint16_t>(*max_u32);
    const int shift = compute_vec_shift(m);
    const float inv_s = exp2_clamped(-shift);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *out_scale = exp2_clamped(shift);
    }

    const int64_t vec_n = numel >> 3;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < vec_n) {
        Bf16Vec8 v = *reinterpret_cast<const Bf16Vec8*>(in_bf16 + (idx << 3));
        *reinterpret_cast<uint4*>(out_fp16 + (idx << 3)) = convert_vec8_scaled(v, inv_s);
    } else {
        const int64_t elem = (vec_n << 3) + (idx - vec_n);
        if (elem < numel) {
            out_fp16[elem] = __float2half_rn(bf16_bits_to_f32(in_bf16[elem]) * inv_s);
        }
    }
}

__global__ __launch_bounds__(256) void pack_v_per_head_bf16_to_fp16_kernel(
    const uint16_t* __restrict__ v_bf16,
    half* __restrict__ v_fp16,
    float* __restrict__ head_scales,
    int num_heads_total,
    int64_t elems_per_head) {

    __shared__ uint16_t warp_max[8];
    __shared__ float s_inv;

    const int bh = blockIdx.x;
    if (bh >= num_heads_total) return;
    const int tid = threadIdx.x;
    const uint16_t* h_in = v_bf16 + static_cast<int64_t>(bh) * elems_per_head;
    half* h_out = v_fp16 + static_cast<int64_t>(bh) * elems_per_head;

    const int64_t vec_n = elems_per_head >> 3;
    uint16_t m = 0u;
    for (int64_t i = tid; i < vec_n; i += 256) {
        Bf16Vec8 v = *reinterpret_cast<const Bf16Vec8*>(h_in + (i << 3));
        m = max(m, vec8_max_abs(v));
    }
    for (int64_t tail = (vec_n << 3) + tid; tail < elems_per_head; tail += 256) {
        m = max(m, static_cast<uint16_t>(h_in[tail] & 0x7FFFu));
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        m = max(m, __shfl_xor_sync(0xffffffffu, m, mask));
    }
    if ((tid & 31) == 0) warp_max[tid >> 5] = m;
    __syncthreads();
    if (tid == 0) {
        uint16_t gm = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gm = max(gm, warp_max[w]);
        int shift = compute_vec_shift(gm);
        head_scales[bh] = exp2_clamped(shift);
        s_inv = exp2_clamped(-shift);
    }
    __syncthreads();
    const float inv_s = s_inv;
    for (int64_t i = tid; i < vec_n; i += 256) {
        Bf16Vec8 v = *reinterpret_cast<const Bf16Vec8*>(h_in + (i << 3));
        *reinterpret_cast<uint4*>(h_out + (i << 3)) = convert_vec8_scaled(v, inv_s);
    }
    for (int64_t tail = (vec_n << 3) + tid; tail < elems_per_head; tail += 256) {
        h_out[tail] = __float2half_rn(bf16_bits_to_f32(h_in[tail]) * inv_s);
    }
}

__global__ __launch_bounds__(256) void unpack_fp16_per_head_to_bf16_kernel(
    const half* __restrict__ in_fp16,
    const float* __restrict__ kv_head_scales,
    __nv_bfloat16* __restrict__ out_bf16,
    int H_q, int gqa_ratio, int64_t elems_per_q_head, int64_t total_elems) {

    const int64_t vec_n = total_elems >> 3;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < vec_n) {
        const int64_t elem0 = idx << 3;
        const int bh_q = static_cast<int>(elem0 / elems_per_q_head);
        const int b = bh_q / H_q;
        const int h_q = bh_q % H_q;
        const int bh_kv = b * (H_q / gqa_ratio) + (h_q / gqa_ratio);
        const float s = __ldg(kv_head_scales + bh_kv);

        uint4 raw = *reinterpret_cast<const uint4*>(in_fp16 + elem0);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
        float2 f0 = __half22float2(h2[0]);
        float2 f1 = __half22float2(h2[1]);
        float2 f2 = __half22float2(h2[2]);
        float2 f3 = __half22float2(h2[3]);
        Bf16Vec8 out = pack_f32x8_to_bf16(
            f0.x * s, f0.y * s, f1.x * s, f1.y * s,
            f2.x * s, f2.y * s, f3.x * s, f3.y * s);
        *reinterpret_cast<Bf16Vec8*>(out_bf16 + elem0) = out;
    } else {
        const int64_t elem = (vec_n << 3) + (idx - vec_n);
        if (elem < total_elems) {
            const int bh_q = static_cast<int>(elem / elems_per_q_head);
            const int b = bh_q / H_q;
            const int h_q = bh_q % H_q;
            const int bh_kv = b * (H_q / gqa_ratio) + (h_q / gqa_ratio);
            const float s = __ldg(kv_head_scales + bh_kv);
            out_bf16[elem] = __float2bfloat16_rn(__half2float(in_fp16[elem]) * s);
        }
    }
}

__global__ __launch_bounds__(256) void unpack_fp16_scalar_scale_to_bf16_kernel(
    const half* __restrict__ in_fp16,
    const float* __restrict__ scale_ptr,
    float extra_mul,
    __nv_bfloat16* __restrict__ out_bf16,
    int64_t total_elems) {

    const float s = (*scale_ptr) * extra_mul;
    const int64_t vec_n = total_elems >> 3;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < vec_n) {
        const int64_t elem0 = idx << 3;
        uint4 raw = *reinterpret_cast<const uint4*>(in_fp16 + elem0);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
        float2 f0 = __half22float2(h2[0]);
        float2 f1 = __half22float2(h2[1]);
        float2 f2 = __half22float2(h2[2]);
        float2 f3 = __half22float2(h2[3]);
        Bf16Vec8 out = pack_f32x8_to_bf16(
            f0.x * s, f0.y * s, f1.x * s, f1.y * s,
            f2.x * s, f2.y * s, f3.x * s, f3.y * s);
        *reinterpret_cast<Bf16Vec8*>(out_bf16 + elem0) = out;
    } else {
        const int64_t elem = (vec_n << 3) + (idx - vec_n);
        if (elem < total_elems) {
            out_bf16[elem] = __float2bfloat16_rn(__half2float(in_fp16[elem]) * s);
        }
    }
}

__global__ __launch_bounds__(256) void pack_do_per_q_head_bf16_to_fp16_kernel(
    const uint16_t* __restrict__ do_bf16,
    const float* __restrict__ kv_head_scales,
    const float* __restrict__ s_q_ptr,
    const float* __restrict__ s_k_ptr,
    half* __restrict__ do_fp16,
    float* __restrict__ do_head_scales,
    int num_q_heads_total,
    int H_q,
    int H_kv,
    int gqa_ratio,
    int64_t elems_per_head) {

    __shared__ uint16_t warp_max[8];
    __shared__ float s_inv;

    const int bh_q = blockIdx.x;
    if (bh_q >= num_q_heads_total) return;
    const int tid = threadIdx.x;

    const int b = bh_q / H_q;
    const int h_q = bh_q % H_q;
    const int bh_kv = b * H_kv + (h_q / gqa_ratio);
    const float sv = __ldg(kv_head_scales + bh_kv);

    const uint16_t* h_in = do_bf16 + static_cast<int64_t>(bh_q) * elems_per_head;
    half* h_out = do_fp16 + static_cast<int64_t>(bh_q) * elems_per_head;
    const bool aligned8 = ((elems_per_head & 7) == 0);
    const int64_t vec_n = aligned8 ? (elems_per_head >> 3) : 0;

    uint16_t m = 0u;
    for (int64_t i = tid; i < vec_n; i += 256) {
        Bf16Vec8 v = *reinterpret_cast<const Bf16Vec8*>(h_in + (i << 3));
        m = max(m, vec8_max_abs(v));
    }
    for (int64_t tail = (vec_n << 3) + tid; tail < elems_per_head; tail += 256) {
        m = max(m, static_cast<uint16_t>(h_in[tail] & 0x7FFFu));
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        m = max(m, __shfl_xor_sync(0xffffffffu, m, mask));
    }
    if ((tid & 31) == 0) warp_max[tid >> 5] = m;
    __syncthreads();
    if (tid == 0) {
        uint16_t gm = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gm = max(gm, warp_max[w]);
        const float max_scaled = bf16_bits_to_f32(gm) * sv;
        int shift = compute_f32_headroom_shift(max_scaled);
        const float qk_prod = (*s_q_ptr) * (*s_k_ptr);
        if (qk_prod > 0.0f) {
            const int qk_exp = (static_cast<int>(__float_as_uint(qk_prod) >> 23) & 0xFF) - 127;
            int extra = qk_exp + 22;
            extra = extra < 0 ? 0 : (extra > 14 ? 14 : extra);
            shift += extra;
            if (shift > 126) shift = 126;
        }
        do_head_scales[bh_q] = exp2_clamped(shift);
        s_inv = exp2_clamped(-shift);
    }
    __syncthreads();

    const float inv_s = s_inv;
    for (int64_t i = tid; i < vec_n; i += 256) {
        Bf16Vec8 v = *reinterpret_cast<const Bf16Vec8*>(h_in + (i << 3));
        __half2 h0 = __floats2half2_rn((bf16_bits_to_f32(v.u[0]) * sv) * inv_s, (bf16_bits_to_f32(v.u[1]) * sv) * inv_s);
        __half2 h1 = __floats2half2_rn((bf16_bits_to_f32(v.u[2]) * sv) * inv_s, (bf16_bits_to_f32(v.u[3]) * sv) * inv_s);
        __half2 h2 = __floats2half2_rn((bf16_bits_to_f32(v.u[4]) * sv) * inv_s, (bf16_bits_to_f32(v.u[5]) * sv) * inv_s);
        __half2 h3 = __floats2half2_rn((bf16_bits_to_f32(v.u[6]) * sv) * inv_s, (bf16_bits_to_f32(v.u[7]) * sv) * inv_s);
        uint4 out;
        out.x = *reinterpret_cast<uint32_t*>(&h0);
        out.y = *reinterpret_cast<uint32_t*>(&h1);
        out.z = *reinterpret_cast<uint32_t*>(&h2);
        out.w = *reinterpret_cast<uint32_t*>(&h3);
        *reinterpret_cast<uint4*>(h_out + (i << 3)) = out;
    }
    for (int64_t tail = (vec_n << 3) + tid; tail < elems_per_head; tail += 256) {
        h_out[tail] = __float2half_rn((bf16_bits_to_f32(h_in[tail]) * sv) * inv_s);
    }
}

__global__ __launch_bounds__(256) void unpack_bwd_dq_per_head_to_bf16_kernel(
    const half* __restrict__ dq_fp16,
    const float* __restrict__ do_head_scales,
    const float* __restrict__ s_q_ptr,
    __nv_bfloat16* __restrict__ dq_bf16,
    int64_t elems_per_q_head,
    int64_t total_elems,
    bool aligned8) {

    const float inv_sq = 1.0f / (*s_q_ptr);
    const int64_t vec_n = aligned8 ? (total_elems >> 3) : 0;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < vec_n) {
        const int64_t elem0 = idx << 3;
        const int bh_q = static_cast<int>(elem0 / elems_per_q_head);
        const float s = __ldg(do_head_scales + bh_q) * inv_sq;

        uint4 raw = *reinterpret_cast<const uint4*>(dq_fp16 + elem0);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
        float2 f0 = __half22float2(h2[0]);
        float2 f1 = __half22float2(h2[1]);
        float2 f2 = __half22float2(h2[2]);
        float2 f3 = __half22float2(h2[3]);
        Bf16Vec8 out = pack_f32x8_to_bf16(
            f0.x * s, f0.y * s, f1.x * s, f1.y * s,
            f2.x * s, f2.y * s, f3.x * s, f3.y * s);
        *reinterpret_cast<Bf16Vec8*>(dq_bf16 + elem0) = out;
    } else {
        const int64_t elem = (vec_n << 3) + (idx - vec_n);
        if (elem < total_elems) {
            const int bh_q = static_cast<int>(elem / elems_per_q_head);
            const float s = __ldg(do_head_scales + bh_q) * inv_sq;
            dq_bf16[elem] = __float2bfloat16_rn(__half2float(dq_fp16[elem]) * s);
        }
    }
}

__global__ __launch_bounds__(256) void unpack_bwd_dkv_gqa_to_bf16_kernel(
    const half* __restrict__ dkv_run_fp16,
    const float* __restrict__ do_head_scales,
    const float* __restrict__ denom_scales,
    bool denom_is_per_kv_head,
    __nv_bfloat16* __restrict__ out_bf16,
    int H_q,
    int H_kv,
    int gqa_ratio,
    int64_t elems_per_head,
    int64_t total_kv_elems,
    bool aligned8) {

    const int64_t vec_n = aligned8 ? (total_kv_elems >> 3) : 0;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < vec_n) {
        const int64_t elem0 = idx << 3;
        const int bh_kv = static_cast<int>(elem0 / elems_per_head);
        const int64_t within = elem0 - static_cast<int64_t>(bh_kv) * elems_per_head;
        const int b = bh_kv / H_kv;
        const int h_kv = bh_kv % H_kv;
        const int base_bh_q = b * H_q + h_kv * gqa_ratio;
        const float inv_denom = 1.0f / (denom_is_per_kv_head ? __ldg(denom_scales + bh_kv) : (*denom_scales));

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int g = 0; g < gqa_ratio; ++g) {
            const int bh_q = base_bh_q + g;
            const float s_do = __ldg(do_head_scales + bh_q);
            uint4 raw = *reinterpret_cast<const uint4*>(
                dkv_run_fp16 + static_cast<int64_t>(bh_q) * elems_per_head + within);
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            float2 f0 = __half22float2(h2[0]);
            float2 f1 = __half22float2(h2[1]);
            float2 f2 = __half22float2(h2[2]);
            float2 f3 = __half22float2(h2[3]);
            acc[0] = fmaf(f0.x, s_do, acc[0]);
            acc[1] = fmaf(f0.y, s_do, acc[1]);
            acc[2] = fmaf(f1.x, s_do, acc[2]);
            acc[3] = fmaf(f1.y, s_do, acc[3]);
            acc[4] = fmaf(f2.x, s_do, acc[4]);
            acc[5] = fmaf(f2.y, s_do, acc[5]);
            acc[6] = fmaf(f3.x, s_do, acc[6]);
            acc[7] = fmaf(f3.y, s_do, acc[7]);
        }
        Bf16Vec8 out = pack_f32x8_to_bf16(
            acc[0] * inv_denom, acc[1] * inv_denom, acc[2] * inv_denom, acc[3] * inv_denom,
            acc[4] * inv_denom, acc[5] * inv_denom, acc[6] * inv_denom, acc[7] * inv_denom);
        *reinterpret_cast<Bf16Vec8*>(out_bf16 + elem0) = out;
    } else {
        const int64_t elem = (vec_n << 3) + (idx - vec_n);
        if (elem < total_kv_elems) {
            const int bh_kv = static_cast<int>(elem / elems_per_head);
            const int64_t within = elem - static_cast<int64_t>(bh_kv) * elems_per_head;
            const int b = bh_kv / H_kv;
            const int h_kv = bh_kv % H_kv;
            const int base_bh_q = b * H_q + h_kv * gqa_ratio;
            const float inv_denom = 1.0f / (denom_is_per_kv_head ? __ldg(denom_scales + bh_kv) : (*denom_scales));
            float sum = 0.0f;
            for (int g = 0; g < gqa_ratio; ++g) {
                const int bh_q = base_bh_q + g;
                const float s_do = __ldg(do_head_scales + bh_q);
                sum = fmaf(
                    __half2float(dkv_run_fp16[static_cast<int64_t>(bh_q) * elems_per_head + within]),
                    s_do,
                    sum);
            }
            out_bf16[elem] = __float2bfloat16_rn(sum * inv_denom);
        }
    }
}

// ============================================================================
// 4. Fused BF16 RMSNorm Forward & Backward (LDG.E.128 / STG.E.128 + FP32 Acc)
// ============================================================================
template <bool SAVE_RSTD>
__global__ __launch_bounds__(256) void turing_bf16_rmsnorm_fwd_vec8_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ y,
    float* __restrict__ rstd_out,
    int rows, int cols, float eps) {

    __shared__ float warp_sum[8];
    __shared__ float s_rstd;

    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;

    const uint16_t* rx = x + static_cast<int64_t>(row) * cols;
    uint16_t* ry = y + static_cast<int64_t>(row) * cols;

    float sum_sq = 0.0f;
    if (cols <= 8192) {
        Bf16Vec8 x_regs[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int c = (p * 256 + tid) * 8;
            if (c < cols) {
                x_regs[p] = *reinterpret_cast<const Bf16Vec8*>(rx + c);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float v = bf16_bits_to_f32(x_regs[p].u[i]);
                    sum_sq = fmaf(v, v, sum_sq);
                }
            }
        }
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, mask);
        }
        if ((tid & 31) == 0) warp_sum[tid >> 5] = sum_sq;
        __syncthreads();
        if (tid == 0) {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) total += warp_sum[w];
            float r = rsqrtf(total / static_cast<float>(cols) + eps);
            s_rstd = r;
            if constexpr (SAVE_RSTD) rstd_out[row] = r;
        }
        __syncthreads();
        const float rstd = s_rstd;

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int c = (p * 256 + tid) * 8;
            if (c < cols) {
                uint4 w_raw = __ldg(reinterpret_cast<const uint4*>(weight + c));
                Bf16Vec8 wv;
                *reinterpret_cast<uint4*>(&wv) = w_raw;
                Bf16Vec8 out = pack_f32x8_to_bf16(
                    bf16_bits_to_f32(x_regs[p].u[0]) * rstd * bf16_bits_to_f32(wv.u[0]),
                    bf16_bits_to_f32(x_regs[p].u[1]) * rstd * bf16_bits_to_f32(wv.u[1]),
                    bf16_bits_to_f32(x_regs[p].u[2]) * rstd * bf16_bits_to_f32(wv.u[2]),
                    bf16_bits_to_f32(x_regs[p].u[3]) * rstd * bf16_bits_to_f32(wv.u[3]),
                    bf16_bits_to_f32(x_regs[p].u[4]) * rstd * bf16_bits_to_f32(wv.u[4]),
                    bf16_bits_to_f32(x_regs[p].u[5]) * rstd * bf16_bits_to_f32(wv.u[5]),
                    bf16_bits_to_f32(x_regs[p].u[6]) * rstd * bf16_bits_to_f32(wv.u[6]),
                    bf16_bits_to_f32(x_regs[p].u[7]) * rstd * bf16_bits_to_f32(wv.u[7]));
                *reinterpret_cast<Bf16Vec8*>(ry + c) = out;
            }
        }
    } else {
        for (int c = tid * 8; c < cols; c += 256 * 8) {
            Bf16Vec8 xv = *reinterpret_cast<const Bf16Vec8*>(rx + c);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = bf16_bits_to_f32(xv.u[i]);
                sum_sq = fmaf(v, v, sum_sq);
            }
        }
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, mask);
        }
        if ((tid & 31) == 0) warp_sum[tid >> 5] = sum_sq;
        __syncthreads();
        if (tid == 0) {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) total += warp_sum[w];
            float r = rsqrtf(total / static_cast<float>(cols) + eps);
            s_rstd = r;
            if constexpr (SAVE_RSTD) rstd_out[row] = r;
        }
        __syncthreads();
        const float rstd = s_rstd;
        for (int c = tid * 8; c < cols; c += 256 * 8) {
            Bf16Vec8 xv = *reinterpret_cast<const Bf16Vec8*>(rx + c);
            Bf16Vec8 wv = *reinterpret_cast<const Bf16Vec8*>(weight + c);
            Bf16Vec8 out = pack_f32x8_to_bf16(
                bf16_bits_to_f32(xv.u[0]) * rstd * bf16_bits_to_f32(wv.u[0]),
                bf16_bits_to_f32(xv.u[1]) * rstd * bf16_bits_to_f32(wv.u[1]),
                bf16_bits_to_f32(xv.u[2]) * rstd * bf16_bits_to_f32(wv.u[2]),
                bf16_bits_to_f32(xv.u[3]) * rstd * bf16_bits_to_f32(wv.u[3]),
                bf16_bits_to_f32(xv.u[4]) * rstd * bf16_bits_to_f32(wv.u[4]),
                bf16_bits_to_f32(xv.u[5]) * rstd * bf16_bits_to_f32(wv.u[5]),
                bf16_bits_to_f32(xv.u[6]) * rstd * bf16_bits_to_f32(wv.u[6]),
                bf16_bits_to_f32(xv.u[7]) * rstd * bf16_bits_to_f32(wv.u[7]));
            *reinterpret_cast<Bf16Vec8*>(ry + c) = out;
        }
    }
}

template <bool SAVE_RSTD>
__global__ __launch_bounds__(256) void turing_bf16_rmsnorm_fwd_scalar_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ y,
    float* __restrict__ rstd_out,
    int rows, int cols, float eps) {

    __shared__ float warp_sum[8];
    __shared__ float s_rstd;

    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const uint16_t* rx = x + static_cast<int64_t>(row) * cols;
    uint16_t* ry = y + static_cast<int64_t>(row) * cols;

    float sum_sq = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        float v = bf16_bits_to_f32(rx[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, mask);
    if ((tid & 31) == 0) warp_sum[tid >> 5] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += warp_sum[w];
        float r = rsqrtf(total / static_cast<float>(cols) + eps);
        s_rstd = r;
        if constexpr (SAVE_RSTD) rstd_out[row] = r;
    }
    __syncthreads();
    const float rstd = s_rstd;
    for (int c = tid; c < cols; c += 256) {
        float v = bf16_bits_to_f32(rx[c]) * rstd * bf16_bits_to_f32(weight[c]);
        ry[c] = f32_to_bf16_bits(v);
    }
}

__global__ __launch_bounds__(256) void turing_bf16_rmsnorm_bwd_kernel(
    const uint16_t* __restrict__ dy,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    const float* __restrict__ rstd,
    uint16_t* __restrict__ dx,
    float* __restrict__ dw_f32,
    int rows, int cols, bool aligned8) {

    __shared__ float warp_sum[8];
    __shared__ float s_c1;

    const int tid = threadIdx.x;
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint16_t* rdy = dy + static_cast<int64_t>(row) * cols;
        const uint16_t* rx = x + static_cast<int64_t>(row) * cols;
        uint16_t* rdx = dx + static_cast<int64_t>(row) * cols;
        const float r = rstd[row];

        float dot = 0.0f;
        if (aligned8) {
            for (int c = tid * 8; c < cols; c += 256 * 8) {
                Bf16Vec8 dyv = *reinterpret_cast<const Bf16Vec8*>(rdy + c);
                Bf16Vec8 xv = *reinterpret_cast<const Bf16Vec8*>(rx + c);
                Bf16Vec8 wv = *reinterpret_cast<const Bf16Vec8*>(weight + c);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dot = fmaf(bf16_bits_to_f32(dyv.u[i]) * bf16_bits_to_f32(wv.u[i]),
                               bf16_bits_to_f32(xv.u[i]), dot);
                }
            }
        } else {
            for (int c = tid; c < cols; c += 256) {
                dot = fmaf(bf16_bits_to_f32(rdy[c]) * bf16_bits_to_f32(weight[c]),
                           bf16_bits_to_f32(rx[c]), dot);
            }
        }
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, mask);
        if ((tid & 31) == 0) warp_sum[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0) {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) total += warp_sum[w];
            s_c1 = (total * r * r) / static_cast<float>(cols);
        }
        __syncthreads();
        const float c1 = s_c1;

        if (aligned8) {
            for (int c = tid * 8; c < cols; c += 256 * 8) {
                Bf16Vec8 dyv = *reinterpret_cast<const Bf16Vec8*>(rdy + c);
                Bf16Vec8 xv = *reinterpret_cast<const Bf16Vec8*>(rx + c);
                Bf16Vec8 wv = *reinterpret_cast<const Bf16Vec8*>(weight + c);
                float dx_f[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dy_f = bf16_bits_to_f32(dyv.u[i]);
                    float x_f = bf16_bits_to_f32(xv.u[i]);
                    float w_f = bf16_bits_to_f32(wv.u[i]);
                    dx_f[i] = r * (dy_f * w_f - x_f * c1);
                    atomicAdd(dw_f32 + c + i, dy_f * x_f * r);
                }
                *reinterpret_cast<Bf16Vec8*>(rdx + c) = pack_f32x8_to_bf16(
                    dx_f[0], dx_f[1], dx_f[2], dx_f[3], dx_f[4], dx_f[5], dx_f[6], dx_f[7]);
            }
        } else {
            for (int c = tid; c < cols; c += 256) {
                float dy_f = bf16_bits_to_f32(rdy[c]);
                float x_f = bf16_bits_to_f32(rx[c]);
                float w_f = bf16_bits_to_f32(weight[c]);
                rdx[c] = f32_to_bf16_bits(r * (dy_f * w_f - x_f * c1));
                atomicAdd(dw_f32 + c, dy_f * x_f * r);
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256) void cast_f32_to_bf16_kernel(
    const float* __restrict__ in_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int n) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < n) out_bf16[idx] = __float2bfloat16_rn(in_f32[idx]);
}

// ============================================================================
// 5. Fused BF16 SwiGLU Forward & Backward (LDG.E.128 / STG.E.128 + FP32 Acc)
// ============================================================================
__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__global__ __launch_bounds__(256) void turing_bf16_swiglu_fwd_kernel(
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ up,
    uint16_t* __restrict__ out,
    int64_t numel,
    bool aligned8) {

    if (aligned8) {
        const int64_t vec_n = numel >> 3;
        const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
        if (idx < vec_n) {
            const int64_t base = idx << 3;
            Bf16Vec8 gv = *reinterpret_cast<const Bf16Vec8*>(gate + base);
            Bf16Vec8 uv = *reinterpret_cast<const Bf16Vec8*>(up + base);
            Bf16Vec8 yv = pack_f32x8_to_bf16(
                silu_f32(bf16_bits_to_f32(gv.u[0])) * bf16_bits_to_f32(uv.u[0]),
                silu_f32(bf16_bits_to_f32(gv.u[1])) * bf16_bits_to_f32(uv.u[1]),
                silu_f32(bf16_bits_to_f32(gv.u[2])) * bf16_bits_to_f32(uv.u[2]),
                silu_f32(bf16_bits_to_f32(gv.u[3])) * bf16_bits_to_f32(uv.u[3]),
                silu_f32(bf16_bits_to_f32(gv.u[4])) * bf16_bits_to_f32(uv.u[4]),
                silu_f32(bf16_bits_to_f32(gv.u[5])) * bf16_bits_to_f32(uv.u[5]),
                silu_f32(bf16_bits_to_f32(gv.u[6])) * bf16_bits_to_f32(uv.u[6]),
                silu_f32(bf16_bits_to_f32(gv.u[7])) * bf16_bits_to_f32(uv.u[7]));
            *reinterpret_cast<Bf16Vec8*>(out + base) = yv;
        } else {
            const int64_t elem = (vec_n << 3) + (idx - vec_n);
            if (elem < numel) {
                out[elem] = f32_to_bf16_bits(silu_f32(bf16_bits_to_f32(gate[elem])) * bf16_bits_to_f32(up[elem]));
            }
        }
    } else {
        const int64_t elem = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
        if (elem < numel) {
            out[elem] = f32_to_bf16_bits(silu_f32(bf16_bits_to_f32(gate[elem])) * bf16_bits_to_f32(up[elem]));
        }
    }
}

__global__ __launch_bounds__(256) void turing_bf16_swiglu_bwd_kernel(
    const uint16_t* __restrict__ dy,
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ up,
    uint16_t* __restrict__ dgate,
    uint16_t* __restrict__ dup,
    int64_t numel,
    bool aligned8) {

    auto swiglu_grad = [](float dy_v, float g_v, float u_v, float& dg_out, float& du_out) {
        float sig = 1.0f / (1.0f + __expf(-g_v));
        float silu_g = g_v * sig;
        du_out = dy_v * silu_g;
        dg_out = dy_v * u_v * sig * fmaf(g_v, 1.0f - sig, 1.0f);
    };

    if (aligned8) {
        const int64_t vec_n = numel >> 3;
        const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
        if (idx < vec_n) {
            const int64_t base = idx << 3;
            Bf16Vec8 dyv = *reinterpret_cast<const Bf16Vec8*>(dy + base);
            Bf16Vec8 gv = *reinterpret_cast<const Bf16Vec8*>(gate + base);
            Bf16Vec8 uv = *reinterpret_cast<const Bf16Vec8*>(up + base);
            float dg[8], du[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                swiglu_grad(
                    bf16_bits_to_f32(dyv.u[i]),
                    bf16_bits_to_f32(gv.u[i]),
                    bf16_bits_to_f32(uv.u[i]),
                    dg[i], du[i]);
            }
            *reinterpret_cast<Bf16Vec8*>(dgate + base) = pack_f32x8_to_bf16(
                dg[0], dg[1], dg[2], dg[3], dg[4], dg[5], dg[6], dg[7]);
            *reinterpret_cast<Bf16Vec8*>(dup + base) = pack_f32x8_to_bf16(
                du[0], du[1], du[2], du[3], du[4], du[5], du[6], du[7]);
        } else {
            const int64_t elem = (vec_n << 3) + (idx - vec_n);
            if (elem < numel) {
                float dg, du;
                swiglu_grad(
                    bf16_bits_to_f32(dy[elem]),
                    bf16_bits_to_f32(gate[elem]),
                    bf16_bits_to_f32(up[elem]),
                    dg, du);
                dgate[elem] = f32_to_bf16_bits(dg);
                dup[elem] = f32_to_bf16_bits(du);
            }
        }
    } else {
        const int64_t elem = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
        if (elem < numel) {
            float dg, du;
            swiglu_grad(
                bf16_bits_to_f32(dy[elem]),
                bf16_bits_to_f32(gate[elem]),
                bf16_bits_to_f32(up[elem]),
                dg, du);
            dgate[elem] = f32_to_bf16_bits(dg);
            dup[elem] = f32_to_bf16_bits(du);
        }
    }
}

// ============================================================================
// 6. Fused BF16 RoPE Forward & Backward (Half-Rotated, LDG.E.128 / STG.E.128)
// ============================================================================
template <bool INVERSE>
__global__ __launch_bounds__(256) void turing_bf16_rope_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ cos_bf16,
    const uint16_t* __restrict__ sin_bf16,
    uint16_t* __restrict__ out,
    int64_t stride_xb, int64_t stride_xh, int64_t stride_xs,
    int H, int S, int D, int cos_d, bool aligned8) {

    const int half_d = D >> 1;
    const int total_rows = gridDim.x;
    const int row = blockIdx.x;
    if (row >= total_rows) return;

    const int s = row % S;
    const int bh = row / S;
    const int h = bh % H;
    const int b = bh / H;

    const uint16_t* rx = x + static_cast<int64_t>(b) * stride_xb +
                         static_cast<int64_t>(h) * stride_xh +
                         static_cast<int64_t>(s) * stride_xs;
    uint16_t* ry = out + static_cast<int64_t>(row) * D;
    const uint16_t* rcos = cos_bf16 + static_cast<int64_t>(s) * cos_d;
    const uint16_t* rsin = sin_bf16 + static_cast<int64_t>(s) * cos_d;
    const int cos_second_off = (cos_d == D) ? half_d : 0;

    if (aligned8 && (half_d % 8 == 0)) {
        const int vecs = half_d >> 3;
        for (int v = threadIdx.x; v < vecs; v += 256) {
            const int c = v << 3;
            Bf16Vec8 x1 = *reinterpret_cast<const Bf16Vec8*>(rx + c);
            Bf16Vec8 x2 = *reinterpret_cast<const Bf16Vec8*>(rx + half_d + c);
            Bf16Vec8 c1 = *reinterpret_cast<const Bf16Vec8*>(rcos + c);
            Bf16Vec8 s1 = *reinterpret_cast<const Bf16Vec8*>(rsin + c);
            Bf16Vec8 c2 = *reinterpret_cast<const Bf16Vec8*>(rcos + cos_second_off + c);
            Bf16Vec8 s2 = *reinterpret_cast<const Bf16Vec8*>(rsin + cos_second_off + c);

            float y1[8], y2[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float fx1 = bf16_bits_to_f32(x1.u[i]);
                float fx2 = bf16_bits_to_f32(x2.u[i]);
                float fc1 = bf16_bits_to_f32(c1.u[i]);
                float fs1 = bf16_bits_to_f32(s1.u[i]);
                float fc2 = bf16_bits_to_f32(c2.u[i]);
                float fs2 = bf16_bits_to_f32(s2.u[i]);
                if constexpr (!INVERSE) {
                    y1[i] = fx1 * fc1 - fx2 * fs1;
                    y2[i] = fx2 * fc2 + fx1 * fs2;
                } else {
                    y1[i] = fx1 * fc1 + fx2 * fs2;
                    y2[i] = fx2 * fc2 - fx1 * fs1;
                }
            }
            *reinterpret_cast<Bf16Vec8*>(ry + c) = pack_f32x8_to_bf16(
                y1[0], y1[1], y1[2], y1[3], y1[4], y1[5], y1[6], y1[7]);
            *reinterpret_cast<Bf16Vec8*>(ry + half_d + c) = pack_f32x8_to_bf16(
                y2[0], y2[1], y2[2], y2[3], y2[4], y2[5], y2[6], y2[7]);
        }
    } else {
        for (int c = threadIdx.x; c < half_d; c += 256) {
            float fx1 = bf16_bits_to_f32(rx[c]);
            float fx2 = bf16_bits_to_f32(rx[half_d + c]);
            float fc1 = bf16_bits_to_f32(rcos[c]);
            float fs1 = bf16_bits_to_f32(rsin[c]);
            float fc2 = bf16_bits_to_f32(rcos[cos_second_off + c]);
            float fs2 = bf16_bits_to_f32(rsin[cos_second_off + c]);
            if constexpr (!INVERSE) {
                ry[c] = f32_to_bf16_bits(fx1 * fc1 - fx2 * fs1);
                ry[half_d + c] = f32_to_bf16_bits(fx2 * fc2 + fx1 * fs2);
            } else {
                ry[c] = f32_to_bf16_bits(fx1 * fc1 + fx2 * fs2);
                ry[half_d + c] = f32_to_bf16_bits(fx2 * fc2 - fx1 * fs1);
            }
        }
    }
}

void check_sm75_device(const torch::Tensor& t) {
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5),
                "carbons_kernels.bf16_sdpa requires SM 7.5 (Turing) or newer");
}

bool is_aligned_bhsd(const uint16_t* ptr, int64_t sb, int64_t sh, int64_t ss) {
    return ((reinterpret_cast<uintptr_t>(ptr) % 16u) == 0u) &&
           ((sb % 8) == 0) && ((sh % 8) == 0) && ((ss % 8) == 0);
}

template <int D, bool CAUSAL>
void launch_bwd_dkdv(
    const uint16_t* q_ptr, const uint16_t* k_ptr, const uint16_t* v_ptr, const uint16_t* do_ptr,
    const float* lse_ptr, const float* delta_ptr,
    __nv_bfloat16* dk_ptr, __nv_bfloat16* dv_ptr,
    int64_t sqb, int64_t sqh, int64_t sqs,
    int64_t skb, int64_t skh, int64_t sks,
    int64_t svb, int64_t svh, int64_t svs,
    int64_t sdob, int64_t sdoh, int64_t sdos,
    int B, int H_q, int H_kv, int gqa_ratio, int S_q, int S_kv,
    float softmax_scale,
    bool aligned_q, bool aligned_k, bool aligned_v, bool aligned_do,
    cudaStream_t stream) {

    constexpr int Bc = 32;
    const int num_kv_blocks = (S_kv + Bc - 1) / Bc;
    dim3 grid(H_kv, num_kv_blocks, B);
    sm75_bf16_flash_bwd_dkdv_kernel<D, CAUSAL><<<grid, 128, 0, stream>>>(
        q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dk_ptr, dv_ptr,
        sqb, sqh, sqs, skb, skh, sks, svb, svh, svs, sdob, sdoh, sdos,
        H_q, H_kv, gqa_ratio, S_q, S_kv, softmax_scale,
        aligned_q, aligned_k, aligned_v, aligned_do);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

// ============================================================================
// PyBind11 Entrypoints
// ============================================================================
std::tuple<torch::Tensor, torch::Tensor> sm75_bf16_flash_fwd(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    bool is_causal,
    double softmax_scale,
    bool return_lse) {

    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "Q, K, V must be CUDA tensors");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(), "Q, K, V must be on the same device");
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16 && v.scalar_type() == at::kBFloat16,
                "Q, K, V must have dtype torch.bfloat16");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "Q, K, V must be 4D [B, H, S, D]");
    TORCH_CHECK(q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1,
                "Q, K, V must have contiguous head_dim (stride(-1) == 1)");

    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t S_q = q.size(2);
    const int64_t D = q.size(3);
    const int64_t H_kv = k.size(1);
    const int64_t S_kv = k.size(2);

    TORCH_CHECK(k.size(0) == B && v.size(0) == B, "Batch size mismatch");
    TORCH_CHECK(v.size(1) == H_kv && v.size(2) == S_kv, "K and V shape mismatch");
    TORCH_CHECK(k.size(3) == D && v.size(3) == D, "head_dim mismatch across Q, K, V");
    TORCH_CHECK(D == 64 || D == 128, "sm75_bf16_flash_fwd supports head_dim in {64, 128}");
    TORCH_CHECK(H_kv >= 1 && (H_q % H_kv == 0), "num_heads must be an integer multiple of num_kv_heads");
    TORCH_CHECK(B >= 1 && S_q >= 1 && S_kv >= 1, "B, S_q, S_kv must be >= 1");

    c10::cuda::CUDAGuard device_guard(q.device());
    check_sm75_device(q);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto out = torch::empty({B, H_q, S_q, D}, q.options());
    auto lse = return_lse ? torch::empty({B, H_q, S_q}, q.options().dtype(at::kFloat))
                          : torch::empty({0}, q.options().dtype(at::kFloat));

    const uint16_t* q_ptr = reinterpret_cast<const uint16_t*>(q.data_ptr<at::BFloat16>());
    const uint16_t* k_ptr = reinterpret_cast<const uint16_t*>(k.data_ptr<at::BFloat16>());
    const uint16_t* v_ptr = reinterpret_cast<const uint16_t*>(v.data_ptr<at::BFloat16>());
    __nv_bfloat16* o_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    float* lse_ptr = return_lse ? lse.data_ptr<float>() : nullptr;

    const bool aligned_q = is_aligned_bhsd(q_ptr, q.stride(0), q.stride(1), q.stride(2));
    const bool aligned_k = is_aligned_bhsd(k_ptr, k.stride(0), k.stride(1), k.stride(2));
    const bool aligned_v = is_aligned_bhsd(v_ptr, v.stride(0), v.stride(1), v.stride(2));

    const int num_q_blocks = static_cast<int>((S_q + 63) / 64);
    dim3 grid(static_cast<unsigned int>(H_q), static_cast<unsigned int>(num_q_blocks), static_cast<unsigned int>(B));
    const int gqa_ratio = static_cast<int>(H_q / H_kv);
    const float sc = static_cast<float>(softmax_scale);

    #define LAUNCH_FWD(HD, BC_VAL, CAUSAL_VAL, LSE_VAL) \
        sm75_bf16_flash_fwd_kernel<HD, BC_VAL, CAUSAL_VAL, LSE_VAL><<<grid, 128, 0, stream>>>( \
            q_ptr, k_ptr, v_ptr, o_ptr, lse_ptr, \
            q.stride(0), q.stride(1), q.stride(2), \
            k.stride(0), k.stride(1), k.stride(2), \
            v.stride(0), v.stride(1), v.stride(2), \
            static_cast<int>(H_q), gqa_ratio, static_cast<int>(S_q), static_cast<int>(S_kv), \
            sc, aligned_q, aligned_k, aligned_v)

    if (D == 64) {
        if (is_causal) {
            if (return_lse) { LAUNCH_FWD(64, 64, true, true); }
            else { LAUNCH_FWD(64, 64, true, false); }
        } else {
            if (return_lse) { LAUNCH_FWD(64, 64, false, true); }
            else { LAUNCH_FWD(64, 64, false, false); }
        }
    } else {
        if (is_causal) {
            if (return_lse) { LAUNCH_FWD(128, 32, true, true); }
            else { LAUNCH_FWD(128, 32, true, false); }
        } else {
            if (return_lse) { LAUNCH_FWD(128, 32, false, true); }
            else { LAUNCH_FWD(128, 32, false, false); }
        }
    }
    #undef LAUNCH_FWD

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, lse};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> sm75_bf16_flash_bwd(
    const torch::Tensor& dout,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& out,
    const torch::Tensor& lse,
    bool is_causal,
    double softmax_scale) {

    TORCH_CHECK(dout.is_cuda() && q.is_cuda() && k.is_cuda() && v.is_cuda() && out.is_cuda() && lse.is_cuda(),
                "All backward inputs must be CUDA tensors");
    TORCH_CHECK(dout.scalar_type() == at::kBFloat16 && q.scalar_type() == at::kBFloat16 &&
                k.scalar_type() == at::kBFloat16 && v.scalar_type() == at::kBFloat16 &&
                out.scalar_type() == at::kBFloat16 && lse.scalar_type() == at::kFloat,
                "Expected BF16 dout/q/k/v/out and FP32 lse");
    TORCH_CHECK(dout.stride(3) == 1 && q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1,
                "dout, q, k, v must have stride(-1) == 1");
    TORCH_CHECK(out.is_contiguous() && lse.is_contiguous(), "out and lse must be contiguous");

    const int B = static_cast<int>(q.size(0));
    const int H_q = static_cast<int>(q.size(1));
    const int S_q = static_cast<int>(q.size(2));
    const int D = static_cast<int>(q.size(3));
    const int H_kv = static_cast<int>(k.size(1));
    const int S_kv = static_cast<int>(k.size(2));
    const int gqa_ratio = H_q / H_kv;

    c10::cuda::CUDAGuard device_guard(q.device());
    check_sm75_device(q);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int total_q_rows = B * H_q * S_q;
    auto delta = torch::empty({B, H_q, S_q}, q.options().dtype(at::kFloat));
    auto dq = torch::empty({B, H_q, S_q, D}, q.options());
    auto dk = torch::empty({B, H_kv, S_kv, D}, k.options());
    auto dv = torch::empty({B, H_kv, S_kv, D}, v.options());

    const uint16_t* q_ptr = reinterpret_cast<const uint16_t*>(q.data_ptr<at::BFloat16>());
    const uint16_t* k_ptr = reinterpret_cast<const uint16_t*>(k.data_ptr<at::BFloat16>());
    const uint16_t* v_ptr = reinterpret_cast<const uint16_t*>(v.data_ptr<at::BFloat16>());
    const uint16_t* o_ptr = reinterpret_cast<const uint16_t*>(out.data_ptr<at::BFloat16>());
    const uint16_t* do_ptr = reinterpret_cast<const uint16_t*>(dout.data_ptr<at::BFloat16>());
    const float* lse_ptr = lse.data_ptr<float>();
    float* delta_ptr = delta.data_ptr<float>();

    __nv_bfloat16* dq_ptr = reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>());
    __nv_bfloat16* dk_ptr = reinterpret_cast<__nv_bfloat16*>(dk.data_ptr<at::BFloat16>());
    __nv_bfloat16* dv_ptr = reinterpret_cast<__nv_bfloat16*>(dv.data_ptr<at::BFloat16>());

    const bool aligned_q = is_aligned_bhsd(q_ptr, q.stride(0), q.stride(1), q.stride(2));
    const bool aligned_k = is_aligned_bhsd(k_ptr, k.stride(0), k.stride(1), k.stride(2));
    const bool aligned_v = is_aligned_bhsd(v_ptr, v.stride(0), v.stride(1), v.stride(2));
    const bool aligned_do = is_aligned_bhsd(do_ptr, dout.stride(0), dout.stride(1), dout.stride(2));

    const int delta_blocks = (total_q_rows + 7) / 8;
    if (D == 64) {
        flash_bwd_preprocess_delta_kernel<64><<<delta_blocks, 256, 0, stream>>>(
            o_ptr, do_ptr, delta_ptr, dout.stride(0), dout.stride(1), dout.stride(2),
            H_q, S_q, total_q_rows, aligned_do);
    } else {
        flash_bwd_preprocess_delta_kernel<128><<<delta_blocks, 256, 0, stream>>>(
            o_ptr, do_ptr, delta_ptr, dout.stride(0), dout.stride(1), dout.stride(2),
            H_q, S_q, total_q_rows, aligned_do);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int num_q_blocks = (S_q + 63) / 64;
    dim3 dq_grid(H_q, num_q_blocks, B);
    const float sc = static_cast<float>(softmax_scale);

    if (D == 64) {
        if (is_causal) {
            sm75_bf16_flash_bwd_dq_kernel<64, true><<<dq_grid, 128, 0, stream>>>(
                q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dq_ptr,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2),
                dout.stride(0), dout.stride(1), dout.stride(2),
                H_q, gqa_ratio, S_q, S_kv, sc, aligned_q, aligned_k, aligned_v, aligned_do);
            launch_bwd_dkdv<64, true>(
                q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dk_ptr, dv_ptr,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2),
                dout.stride(0), dout.stride(1), dout.stride(2),
                B, H_q, H_kv, gqa_ratio, S_q, S_kv, sc, aligned_q, aligned_k, aligned_v, aligned_do, stream);
        } else {
            sm75_bf16_flash_bwd_dq_kernel<64, false><<<dq_grid, 128, 0, stream>>>(
                q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dq_ptr,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2),
                dout.stride(0), dout.stride(1), dout.stride(2),
                H_q, gqa_ratio, S_q, S_kv, sc, aligned_q, aligned_k, aligned_v, aligned_do);
            launch_bwd_dkdv<64, false>(
                q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dk_ptr, dv_ptr,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2),
                dout.stride(0), dout.stride(1), dout.stride(2),
                B, H_q, H_kv, gqa_ratio, S_q, S_kv, sc, aligned_q, aligned_k, aligned_v, aligned_do, stream);
        }
    } else {
        if (is_causal) {
            sm75_bf16_flash_bwd_dq_kernel<128, true><<<dq_grid, 128, 0, stream>>>(
                q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dq_ptr,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2),
                dout.stride(0), dout.stride(1), dout.stride(2),
                H_q, gqa_ratio, S_q, S_kv, sc, aligned_q, aligned_k, aligned_v, aligned_do);
            launch_bwd_dkdv<128, true>(
                q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dk_ptr, dv_ptr,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2),
                dout.stride(0), dout.stride(1), dout.stride(2),
                B, H_q, H_kv, gqa_ratio, S_q, S_kv, sc, aligned_q, aligned_k, aligned_v, aligned_do, stream);
        } else {
            sm75_bf16_flash_bwd_dq_kernel<128, false><<<dq_grid, 128, 0, stream>>>(
                q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dq_ptr,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2),
                dout.stride(0), dout.stride(1), dout.stride(2),
                H_q, gqa_ratio, S_q, S_kv, sc, aligned_q, aligned_k, aligned_v, aligned_do);
            launch_bwd_dkdv<128, false>(
                q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dk_ptr, dv_ptr,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2),
                dout.stride(0), dout.stride(1), dout.stride(2),
                B, H_q, H_kv, gqa_ratio, S_q, S_kv, sc, aligned_q, aligned_k, aligned_v, aligned_do, stream);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dk, dv};
}

std::tuple<torch::Tensor, torch::Tensor> pack_bf16_tensor_pow2(const torch::Tensor& x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
                "x must be contiguous CUDA bfloat16");
    c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int64_t numel = x.numel();
    auto max_u32 = torch::zeros({1}, x.options().dtype(at::kUInt32));
    auto out_fp16 = torch::empty_like(x, x.options().dtype(at::kHalf));
    auto out_scale = torch::empty({1}, x.options().dtype(at::kFloat));

    const uint16_t* in_ptr = reinterpret_cast<const uint16_t*>(x.data_ptr<at::BFloat16>());
    const int64_t vec_n = numel >> 3;
    const int64_t total_work = vec_n + (numel & 7);
    const int red_blocks = static_cast<int>(std::min<int64_t>(256, std::max<int64_t>(1, (vec_n + 255) / 256)));
    max_abs_bf16_reduce_kernel<<<red_blocks, 256, 0, stream>>>(in_ptr, max_u32.data_ptr<uint32_t>(), numel);

    const unsigned int pack_blocks = static_cast<unsigned int>((total_work + 255) / 256);
    pack_bf16_to_fp16_from_max_kernel<<<pack_blocks, 256, 0, stream>>>(
        in_ptr, max_u32.data_ptr<uint32_t>(),
        reinterpret_cast<half*>(out_fp16.data_ptr<at::Half>()),
        out_scale.data_ptr<float>(), numel);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_fp16, out_scale};
}

std::tuple<torch::Tensor, torch::Tensor> pack_v_per_head_pow2(const torch::Tensor& v) {
    TORCH_CHECK(v.is_cuda() && v.scalar_type() == at::kBFloat16 && v.dim() == 4 && v.is_contiguous(),
                "v must be 4D contiguous CUDA bfloat16");
    c10::cuda::CUDAGuard device_guard(v.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int num_heads_total = static_cast<int>(v.size(0) * v.size(1));
    const int64_t elems_per_head = v.size(2) * v.size(3);
    auto v_fp16 = torch::empty_like(v, v.options().dtype(at::kHalf));
    auto head_scales = torch::empty({num_heads_total}, v.options().dtype(at::kFloat));

    pack_v_per_head_bf16_to_fp16_kernel<<<num_heads_total, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(v.data_ptr<at::BFloat16>()),
        reinterpret_cast<half*>(v_fp16.data_ptr<at::Half>()),
        head_scales.data_ptr<float>(),
        num_heads_total, elems_per_head);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {v_fp16, head_scales};
}

torch::Tensor unpack_fp16_per_head_pow2(
    const torch::Tensor& out_fp16,
    const torch::Tensor& kv_head_scales,
    int64_t H_kv) {
    TORCH_CHECK(out_fp16.is_cuda() && out_fp16.scalar_type() == at::kHalf && out_fp16.dim() == 4 && out_fp16.is_contiguous(),
                "out_fp16 must be 4D contiguous CUDA float16");
    c10::cuda::CUDAGuard device_guard(out_fp16.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int H_q = static_cast<int>(out_fp16.size(1));
    const int gqa_ratio = H_q / static_cast<int>(H_kv);
    const int64_t elems_per_q_head = out_fp16.size(2) * out_fp16.size(3);
    const int64_t total_elems = out_fp16.numel();
    const int64_t total_work = (total_elems >> 3) + (total_elems & 7);

    auto out_bf16 = torch::empty_like(out_fp16, out_fp16.options().dtype(at::kBFloat16));
    unpack_fp16_per_head_to_bf16_kernel<<<static_cast<unsigned int>((total_work + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const half*>(out_fp16.data_ptr<at::Half>()),
        kv_head_scales.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr<at::BFloat16>()),
        H_q, gqa_ratio, elems_per_q_head, total_elems);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_bf16;
}

torch::Tensor unpack_fp16_scalar_pow2(
    const torch::Tensor& in_fp16,
    const torch::Tensor& scale_tensor,
    double extra_mul) {
    TORCH_CHECK(in_fp16.is_cuda() && in_fp16.scalar_type() == at::kHalf && in_fp16.is_contiguous(),
                "in_fp16 must be contiguous CUDA float16");
    c10::cuda::CUDAGuard device_guard(in_fp16.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int64_t total_elems = in_fp16.numel();
    const int64_t total_work = (total_elems >> 3) + (total_elems & 7);
    auto out_bf16 = torch::empty_like(in_fp16, in_fp16.options().dtype(at::kBFloat16));
    unpack_fp16_scalar_scale_to_bf16_kernel<<<static_cast<unsigned int>((total_work + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const half*>(in_fp16.data_ptr<at::Half>()),
        scale_tensor.data_ptr<float>(),
        static_cast<float>(extra_mul),
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr<at::BFloat16>()),
        total_elems);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_bf16;
}

std::tuple<torch::Tensor, torch::Tensor> pack_do_scaled_per_head_pow2(
    const torch::Tensor& do_bf16,
    const torch::Tensor& kv_head_scales,
    const torch::Tensor& s_q_tensor,
    const torch::Tensor& s_k_tensor,
    int64_t H_kv64) {
    TORCH_CHECK(do_bf16.is_cuda() && do_bf16.scalar_type() == at::kBFloat16 && do_bf16.dim() == 4 && do_bf16.is_contiguous(),
                "do_bf16 must be 4D contiguous CUDA bfloat16");
    TORCH_CHECK(kv_head_scales.is_cuda() && kv_head_scales.scalar_type() == at::kFloat && kv_head_scales.is_contiguous(),
                "kv_head_scales must be contiguous CUDA float32");
    TORCH_CHECK(s_q_tensor.is_cuda() && s_k_tensor.is_cuda(), "s_q_tensor and s_k_tensor must be CUDA tensors");
    c10::cuda::CUDAGuard device_guard(do_bf16.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int B = static_cast<int>(do_bf16.size(0));
    const int H_q = static_cast<int>(do_bf16.size(1));
    const int H_kv = static_cast<int>(H_kv64);
    const int gqa_ratio = H_q / H_kv;
    const int num_q_heads_total = B * H_q;
    const int64_t elems_per_head = do_bf16.size(2) * do_bf16.size(3);

    auto do_fp16 = torch::empty_like(do_bf16, do_bf16.options().dtype(at::kHalf));
    auto do_head_scales = torch::empty({static_cast<int64_t>(num_q_heads_total)}, do_bf16.options().dtype(at::kFloat));

    pack_do_per_q_head_bf16_to_fp16_kernel<<<static_cast<unsigned int>(num_q_heads_total), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(do_bf16.data_ptr<at::BFloat16>()),
        kv_head_scales.data_ptr<float>(),
        s_q_tensor.data_ptr<float>(),
        s_k_tensor.data_ptr<float>(),
        reinterpret_cast<half*>(do_fp16.data_ptr<at::Half>()),
        do_head_scales.data_ptr<float>(),
        num_q_heads_total,
        H_q,
        H_kv,
        gqa_ratio,
        elems_per_head);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {do_fp16, do_head_scales};
}

torch::Tensor unpack_bwd_dq_per_head_pow2(
    const torch::Tensor& dq_fp16,
    const torch::Tensor& do_head_scales,
    const torch::Tensor& s_q_tensor) {
    TORCH_CHECK(dq_fp16.is_cuda() && dq_fp16.scalar_type() == at::kHalf && dq_fp16.dim() == 4 && dq_fp16.is_contiguous(),
                "dq_fp16 must be 4D contiguous CUDA float16");
    c10::cuda::CUDAGuard device_guard(dq_fp16.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int64_t elems_per_q_head = dq_fp16.size(2) * dq_fp16.size(3);
    const int64_t total_elems = dq_fp16.numel();
    const bool aligned8 = ((elems_per_q_head & 7) == 0);
    const int64_t total_work = aligned8 ? (total_elems >> 3) : total_elems;
    const int64_t blocks64 = (total_work + 255) / 256;
    TORCH_CHECK(blocks64 <= 2147483647LL, "unpack_bwd_dq grid exceeds CUDA maxGridSize.x");

    auto out_bf16 = torch::empty_like(dq_fp16, dq_fp16.options().dtype(at::kBFloat16));
    unpack_bwd_dq_per_head_to_bf16_kernel<<<static_cast<unsigned int>(blocks64), 256, 0, stream>>>(
        reinterpret_cast<const half*>(dq_fp16.data_ptr<at::Half>()),
        do_head_scales.data_ptr<float>(),
        s_q_tensor.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr<at::BFloat16>()),
        elems_per_q_head,
        total_elems,
        aligned8);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_bf16;
}

torch::Tensor unpack_bwd_dkv_per_head_pow2(
    const torch::Tensor& dkv_run_fp16,
    const torch::Tensor& do_head_scales,
    const torch::Tensor& denom_scales,
    int64_t H_kv64,
    bool denom_is_per_kv_head) {
    TORCH_CHECK(dkv_run_fp16.is_cuda() && dkv_run_fp16.scalar_type() == at::kHalf && dkv_run_fp16.dim() == 4 && dkv_run_fp16.is_contiguous(),
                "dkv_run_fp16 must be 4D contiguous CUDA float16");
    c10::cuda::CUDAGuard device_guard(dkv_run_fp16.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int64_t B64 = dkv_run_fp16.size(0);
    const int H_q = static_cast<int>(dkv_run_fp16.size(1));
    const int64_t S_kv64 = dkv_run_fp16.size(2);
    const int64_t D64 = dkv_run_fp16.size(3);
    const int H_kv = static_cast<int>(H_kv64);
    const int gqa_ratio = H_q / H_kv;
    const int64_t elems_per_head = S_kv64 * D64;
    const int64_t total_kv_elems = B64 * H_kv64 * elems_per_head;
    const bool aligned8 = ((elems_per_head & 7) == 0);
    const int64_t total_work = aligned8 ? (total_kv_elems >> 3) : total_kv_elems;
    const int64_t blocks64 = (total_work + 255) / 256;
    TORCH_CHECK(blocks64 <= 2147483647LL, "unpack_bwd_dkv grid exceeds CUDA maxGridSize.x");

    auto out_bf16 = torch::empty({B64, H_kv64, S_kv64, D64}, dkv_run_fp16.options().dtype(at::kBFloat16));
    unpack_bwd_dkv_gqa_to_bf16_kernel<<<static_cast<unsigned int>(blocks64), 256, 0, stream>>>(
        reinterpret_cast<const half*>(dkv_run_fp16.data_ptr<at::Half>()),
        do_head_scales.data_ptr<float>(),
        denom_scales.data_ptr<float>(),
        denom_is_per_kv_head,
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr<at::BFloat16>()),
        H_q,
        H_kv,
        gqa_ratio,
        elems_per_head,
        total_kv_elems,
        aligned8);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_bf16;
}

std::tuple<torch::Tensor, torch::Tensor> turing_bf16_rmsnorm_fwd(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    double eps,
    bool save_rstd) {

    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "x and weight must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16,
                "x and weight must be torch.bfloat16");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(), "x and weight must be contiguous");
    TORCH_CHECK(weight.dim() == 1 && x.dim() >= 1 && x.size(-1) == weight.size(0),
                "weight shape must match x.size(-1)");

    c10::cuda::CUDAGuard device_guard(x.device());
    check_sm75_device(x);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int cols = static_cast<int>(x.size(-1));
    const int rows = static_cast<int>(x.numel() / cols);
    auto y = torch::empty_like(x);
    auto rstd = save_rstd ? torch::empty({rows}, x.options().dtype(at::kFloat))
                          : torch::empty({0}, x.options().dtype(at::kFloat));

    const uint16_t* x_ptr = reinterpret_cast<const uint16_t*>(x.data_ptr<at::BFloat16>());
    const uint16_t* w_ptr = reinterpret_cast<const uint16_t*>(weight.data_ptr<at::BFloat16>());
    uint16_t* y_ptr = reinterpret_cast<uint16_t*>(y.data_ptr<at::BFloat16>());
    float* rstd_ptr = save_rstd ? rstd.data_ptr<float>() : nullptr;

    const bool aligned8 = ((cols % 8) == 0) &&
                          ((reinterpret_cast<uintptr_t>(x_ptr) % 16u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(w_ptr) % 16u) == 0u);

    if (aligned8) {
        if (save_rstd) {
            turing_bf16_rmsnorm_fwd_vec8_kernel<true><<<rows, 256, 0, stream>>>(
                x_ptr, w_ptr, y_ptr, rstd_ptr, rows, cols, static_cast<float>(eps));
        } else {
            turing_bf16_rmsnorm_fwd_vec8_kernel<false><<<rows, 256, 0, stream>>>(
                x_ptr, w_ptr, y_ptr, nullptr, rows, cols, static_cast<float>(eps));
        }
    } else {
        if (save_rstd) {
            turing_bf16_rmsnorm_fwd_scalar_kernel<true><<<rows, 256, 0, stream>>>(
                x_ptr, w_ptr, y_ptr, rstd_ptr, rows, cols, static_cast<float>(eps));
        } else {
            turing_bf16_rmsnorm_fwd_scalar_kernel<false><<<rows, 256, 0, stream>>>(
                x_ptr, w_ptr, y_ptr, nullptr, rows, cols, static_cast<float>(eps));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y, rstd};
}

std::tuple<torch::Tensor, torch::Tensor> turing_bf16_rmsnorm_bwd(
    const torch::Tensor& dy,
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& rstd) {

    TORCH_CHECK(dy.is_cuda() && x.is_cuda() && weight.is_cuda() && rstd.is_cuda(),
                "dy, x, weight, rstd must be CUDA tensors");
    TORCH_CHECK(dy.is_contiguous() && x.is_contiguous() && weight.is_contiguous() && rstd.is_contiguous(),
                "dy, x, weight, rstd must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int cols = static_cast<int>(x.size(-1));
    const int rows = static_cast<int>(x.numel() / cols);
    auto dx = torch::empty_like(x);
    auto dw_f32 = torch::zeros({cols}, x.options().dtype(at::kFloat));
    auto dw = torch::empty_like(weight);

    const uint16_t* dy_ptr = reinterpret_cast<const uint16_t*>(dy.data_ptr<at::BFloat16>());
    const uint16_t* x_ptr = reinterpret_cast<const uint16_t*>(x.data_ptr<at::BFloat16>());
    const uint16_t* w_ptr = reinterpret_cast<const uint16_t*>(weight.data_ptr<at::BFloat16>());
    uint16_t* dx_ptr = reinterpret_cast<uint16_t*>(dx.data_ptr<at::BFloat16>());

    const bool aligned8 = ((cols % 8) == 0) &&
                          ((reinterpret_cast<uintptr_t>(dy_ptr) % 16u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(x_ptr) % 16u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(w_ptr) % 16u) == 0u);

    const int grid_rows = std::min(rows, 576);
    turing_bf16_rmsnorm_bwd_kernel<<<grid_rows, 256, 0, stream>>>(
        dy_ptr, x_ptr, w_ptr, rstd.data_ptr<float>(), dx_ptr, dw_f32.data_ptr<float>(),
        rows, cols, aligned8);
    cast_f32_to_bf16_kernel<<<(cols + 255) / 256, 256, 0, stream>>>(
        dw_f32.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(dw.data_ptr<at::BFloat16>()), cols);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, dw};
}

torch::Tensor turing_bf16_swiglu_fwd(const torch::Tensor& gate, const torch::Tensor& up) {
    TORCH_CHECK(gate.is_cuda() && up.is_cuda(), "gate and up must be CUDA tensors");
    TORCH_CHECK(gate.scalar_type() == at::kBFloat16 && up.scalar_type() == at::kBFloat16,
                "gate and up must be torch.bfloat16");
    TORCH_CHECK(gate.sizes() == up.sizes(), "gate and up must have matching shapes");
    TORCH_CHECK(gate.is_contiguous() && up.is_contiguous(), "gate and up must be contiguous");

    c10::cuda::CUDAGuard device_guard(gate.device());
    check_sm75_device(gate);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto out = torch::empty_like(gate);
    const int64_t numel = gate.numel();
    if (numel == 0) return out;

    const uint16_t* g_ptr = reinterpret_cast<const uint16_t*>(gate.data_ptr<at::BFloat16>());
    const uint16_t* u_ptr = reinterpret_cast<const uint16_t*>(up.data_ptr<at::BFloat16>());
    uint16_t* o_ptr = reinterpret_cast<uint16_t*>(out.data_ptr<at::BFloat16>());

    const bool aligned8 = ((reinterpret_cast<uintptr_t>(g_ptr) % 16u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(u_ptr) % 16u) == 0u);
    const int64_t work = aligned8 ? ((numel >> 3) + (numel & 7)) : numel;
    turing_bf16_swiglu_fwd_kernel<<<static_cast<unsigned int>((work + 255) / 256), 256, 0, stream>>>(
        g_ptr, u_ptr, o_ptr, numel, aligned8);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> turing_bf16_swiglu_bwd(
    const torch::Tensor& dy,
    const torch::Tensor& gate,
    const torch::Tensor& up) {

    TORCH_CHECK(dy.is_cuda() && gate.is_cuda() && up.is_cuda(), "dy, gate, up must be CUDA tensors");
    TORCH_CHECK(dy.is_contiguous() && gate.is_contiguous() && up.is_contiguous(),
                "dy, gate, up must be contiguous");

    c10::cuda::CUDAGuard device_guard(gate.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto dgate = torch::empty_like(gate);
    auto dup = torch::empty_like(up);
    const int64_t numel = gate.numel();
    if (numel == 0) return {dgate, dup};

    const uint16_t* dy_ptr = reinterpret_cast<const uint16_t*>(dy.data_ptr<at::BFloat16>());
    const uint16_t* g_ptr = reinterpret_cast<const uint16_t*>(gate.data_ptr<at::BFloat16>());
    const uint16_t* u_ptr = reinterpret_cast<const uint16_t*>(up.data_ptr<at::BFloat16>());
    uint16_t* dg_ptr = reinterpret_cast<uint16_t*>(dgate.data_ptr<at::BFloat16>());
    uint16_t* du_ptr = reinterpret_cast<uint16_t*>(dup.data_ptr<at::BFloat16>());

    const bool aligned8 = ((reinterpret_cast<uintptr_t>(dy_ptr) % 16u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(g_ptr) % 16u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(u_ptr) % 16u) == 0u);
    const int64_t work = aligned8 ? ((numel >> 3) + (numel & 7)) : numel;
    turing_bf16_swiglu_bwd_kernel<<<static_cast<unsigned int>((work + 255) / 256), 256, 0, stream>>>(
        dy_ptr, g_ptr, u_ptr, dg_ptr, du_ptr, numel, aligned8);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dgate, dup};
}

torch::Tensor turing_bf16_rope_run(
    const torch::Tensor& x,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    bool inverse) {

    TORCH_CHECK(x.is_cuda() && cos.is_cuda() && sin.is_cuda(), "x, cos, sin must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && cos.scalar_type() == at::kBFloat16 && sin.scalar_type() == at::kBFloat16,
                "x, cos, sin must be torch.bfloat16");
    TORCH_CHECK(x.dim() == 4 && x.stride(3) == 1, "x must be 4D [B, H, S, D] with stride(-1) == 1");
    TORCH_CHECK(cos.is_contiguous() && sin.is_contiguous(), "cos and sin must be contiguous");

    const int B = static_cast<int>(x.size(0));
    const int H = static_cast<int>(x.size(1));
    const int S = static_cast<int>(x.size(2));
    const int D = static_cast<int>(x.size(3));
    TORCH_CHECK((D % 2) == 0, "RoPE head_dim D must be even");
    const int cos_d = static_cast<int>(cos.size(-1));
    TORCH_CHECK(cos_d == D || cos_d == (D / 2), "cos/sin last dim must be D or D/2");
    TORCH_CHECK(cos.numel() == static_cast<int64_t>(S) * cos_d && sin.numel() == static_cast<int64_t>(S) * cos_d,
                "cos/sin must have S * D (or S * D/2) elements");

    c10::cuda::CUDAGuard device_guard(x.device());
    check_sm75_device(x);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto out = torch::empty({B, H, S, D}, x.options());
    const uint16_t* x_ptr = reinterpret_cast<const uint16_t*>(x.data_ptr<at::BFloat16>());
    const uint16_t* c_ptr = reinterpret_cast<const uint16_t*>(cos.data_ptr<at::BFloat16>());
    const uint16_t* s_ptr = reinterpret_cast<const uint16_t*>(sin.data_ptr<at::BFloat16>());
    uint16_t* o_ptr = reinterpret_cast<uint16_t*>(out.data_ptr<at::BFloat16>());

    const bool aligned8 = is_aligned_bhsd(x_ptr, x.stride(0), x.stride(1), x.stride(2)) &&
                          ((reinterpret_cast<uintptr_t>(c_ptr) % 16u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(s_ptr) % 16u) == 0u);

    const int total_rows = B * H * S;
    if (!inverse) {
        turing_bf16_rope_kernel<false><<<total_rows, 256, 0, stream>>>(
            x_ptr, c_ptr, s_ptr, o_ptr, x.stride(0), x.stride(1), x.stride(2),
            H, S, D, cos_d, aligned8);
    } else {
        turing_bf16_rope_kernel<true><<<total_rows, 256, 0, stream>>>(
            x_ptr, c_ptr, s_ptr, o_ptr, x.stride(0), x.stride(1), x.stride(2),
            H, S, D, cos_d, aligned8);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sm75_bf16_flash_fwd", &sm75_bf16_flash_fwd, "SM 7.5 micro-scaled BF16 FlashAttention-2 forward");
    m.def("sm75_bf16_flash_bwd", &sm75_bf16_flash_bwd, "SM 7.5 micro-scaled BF16 FlashAttention-2 backward");
    m.def("pack_bf16_tensor_pow2", &pack_bf16_tensor_pow2, "Lossless 2^E BF16->FP16 tensor pack");
    m.def("pack_v_per_head_pow2", &pack_v_per_head_pow2, "Lossless per-head 2^E BF16->FP16 V pack");
    m.def("pack_do_scaled_per_head_pow2", &pack_do_scaled_per_head_pow2, "Headroom-safe per-head 2^E dO*s_v pack");
    m.def("unpack_fp16_per_head_pow2", &unpack_fp16_per_head_pow2, "Per-head 2^E FP16->BF16 output unpack");
    m.def("unpack_fp16_scalar_pow2", &unpack_fp16_scalar_pow2, "Scalar 2^E FP16->BF16 unpack");
    m.def("unpack_bwd_dq_per_head_pow2", &unpack_bwd_dq_per_head_pow2, "Per-head 2^E FP16->BF16 dQ unpack");
    m.def("unpack_bwd_dkv_per_head_pow2", &unpack_bwd_dkv_per_head_pow2, "Per-head GQA-reduced 2^E FP16->BF16 dK/dV unpack");
    m.def("turing_bf16_rmsnorm_fwd", &turing_bf16_rmsnorm_fwd, "SM 7.5 fused BF16 RMSNorm forward");
    m.def("turing_bf16_rmsnorm_bwd", &turing_bf16_rmsnorm_bwd, "SM 7.5 fused BF16 RMSNorm backward");
    m.def("turing_bf16_swiglu_fwd", &turing_bf16_swiglu_fwd, "SM 7.5 fused BF16 SwiGLU forward");
    m.def("turing_bf16_swiglu_bwd", &turing_bf16_swiglu_bwd, "SM 7.5 fused BF16 SwiGLU backward");
    m.def("turing_bf16_rope_run", &turing_bf16_rope_run, "SM 7.5 fused BF16 RoPE forward/inverse");
}
