// SM 7.5 (Turing) micro-scaled BF16 Tensor Core CUDA kernels
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <algorithm>
#include <tuple>

namespace {

constexpr int BK = 32;
constexpr int64_t MAX_DIM = 1LL << 30;

struct alignas(16) Bf16Vec8 {
    uint16_t u[8];
};

__device__ __forceinline__ float exp2_clamped(int exp_unbiased) {
    int e = exp_unbiased < -126 ? -126 : (exp_unbiased > 126 ? 126 : exp_unbiased);
    uint32_t bits = static_cast<uint32_t>(127 + e) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float rescale_pow2_pair(float raw, float sa, float sb) {
    // sa and sb are either 0.0f (all-zero block/row sentinel) or exact normal
    // positive powers of two (2^ea, 2^eb with ea, eb in [-126, 113]).
    // Adding exponents before scaling via ldexpf avoids BOTH intermediate
    // scale-product underflow (2^-76 * 2^-76 -> 0) and intermediate
    // accumulator-times-large-scale overflow (2^28 * 2^106 -> inf).
    if (sa == 0.0f || sb == 0.0f) {
        return 0.0f;
    }
    const int ea = static_cast<int>((__float_as_uint(sa) >> 23) & 0xFFu) - 127;
    const int eb = static_cast<int>((__float_as_uint(sb) >> 23) & 0xFFu) - 127;
    return ldexpf(raw, ea + eb);
}

__device__ __forceinline__ int compute_vec_shift(uint16_t max_abs_bits) {
    if (max_abs_bits == 0) {
        return 0;
    }
    int biased = static_cast<int>(max_abs_bits >> 7);
    int e_unbiased = (biased == 0) ? -126 : (biased - 127);
    int shift = e_unbiased - 14;
    return shift < -126 ? -126 : (shift > 113 ? 113 : shift);
}

__device__ __forceinline__ int compute_tile_shift(uint16_t max_abs_bits) {
    if (max_abs_bits == 0) {
        return 0;
    }
    int biased = static_cast<int>(max_abs_bits >> 7);
    int e_unbiased = (biased == 0) ? -126 : (biased - 127);
    if (e_unbiased >= 0 && e_unbiased <= 14) {
        return 0;
    }
    int shift = e_unbiased - 14;
    return shift < -126 ? -126 : (shift > 113 ? 113 : shift);
}

__device__ __forceinline__ uint16_t vec8_max_abs(const Bf16Vec8& v) {
    uint16_t m0 = max(static_cast<uint16_t>(v.u[0] & 0x7FFFu), static_cast<uint16_t>(v.u[1] & 0x7FFFu));
    uint16_t m1 = max(static_cast<uint16_t>(v.u[2] & 0x7FFFu), static_cast<uint16_t>(v.u[3] & 0x7FFFu));
    uint16_t m2 = max(static_cast<uint16_t>(v.u[4] & 0x7FFFu), static_cast<uint16_t>(v.u[5] & 0x7FFFu));
    uint16_t m3 = max(static_cast<uint16_t>(v.u[6] & 0x7FFFu), static_cast<uint16_t>(v.u[7] & 0x7FFFu));
    return max(max(m0, m1), max(m2, m3));
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t raw) {
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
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

__device__ __forceinline__ uint4 convert_vec8_per_col_scaled(const Bf16Vec8& v, const float* inv_scales) {
    __half2 h0 = __floats2half2_rn(bf16_bits_to_f32(v.u[0]) * inv_scales[0], bf16_bits_to_f32(v.u[1]) * inv_scales[1]);
    __half2 h1 = __floats2half2_rn(bf16_bits_to_f32(v.u[2]) * inv_scales[2], bf16_bits_to_f32(v.u[3]) * inv_scales[3]);
    __half2 h2 = __floats2half2_rn(bf16_bits_to_f32(v.u[4]) * inv_scales[4], bf16_bits_to_f32(v.u[5]) * inv_scales[5]);
    __half2 h3 = __floats2half2_rn(bf16_bits_to_f32(v.u[6]) * inv_scales[6], bf16_bits_to_f32(v.u[7]) * inv_scales[7]);
    uint4 out;
    out.x = *reinterpret_cast<uint32_t*>(&h0);
    out.y = *reinterpret_cast<uint32_t*>(&h1);
    out.z = *reinterpret_cast<uint32_t*>(&h2);
    out.w = *reinterpret_cast<uint32_t*>(&h3);
    return out;
}

__device__ __forceinline__ int swiz32_offset(int row, int col) {
    return row * BK + (col ^ (((row >> 1) & 3) << 3));
}

template <int BN>
__device__ __forceinline__ int swiz_kn_offset(int k, int n) {
    return k * BN + (n ^ ((k & 7) << 3));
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

__device__ __forceinline__ Bf16Vec8 load_bf16_vec8(
    const uint16_t* base, int row, int col, int max_rows, int max_cols, bool aligned8) {
    Bf16Vec8 v{};
    if (row < max_rows) {
        if (aligned8 && (col + 8 <= max_cols)) {
            *reinterpret_cast<uint4*>(&v) = *reinterpret_cast<const uint4*>(base + static_cast<size_t>(row) * max_cols + col);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v.u[i] = (col + i < max_cols) ? base[static_cast<size_t>(row) * max_cols + col + i] : 0u;
            }
        }
    }
    return v;
}

__global__ __launch_bounds__(256) void quantize_bf16_rowmajor_k32_kernel(
    const uint16_t* __restrict__ in_bf16,
    half* __restrict__ out_fp16,
    float* __restrict__ out_scales,
    int rows, int cols, int rows_pad, int cols_pad, bool aligned8) {

    const int64_t tile_idx = static_cast<int64_t>(blockIdx.x) * 64 + (threadIdx.x >> 2);
    const int num_k_tiles = cols_pad / BK;
    const int64_t total_tiles = static_cast<int64_t>(rows_pad) * num_k_tiles;
    if (tile_idx >= total_tiles) {
        return;
    }
    const int row = static_cast<int>(tile_idx / num_k_tiles);
    const int kt = static_cast<int>(tile_idx % num_k_tiles);
    const int lane4 = threadIdx.x & 3;
    const int col = kt * BK + lane4 * 8;

    Bf16Vec8 v{};
    if (row < rows) {
        v = load_bf16_vec8(in_bf16, row, col, rows, cols, aligned8);
    }
    uint16_t m = vec8_max_abs(v);
    m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
    int shift = compute_vec_shift(m);
    float inv_s = exp2_clamped(-shift);
    uint4 packed = convert_vec8_scaled(v, inv_s);
    *reinterpret_cast<uint4*>(out_fp16 + static_cast<size_t>(row) * cols_pad + col) = packed;
    if (lane4 == 0) {
        out_scales[static_cast<size_t>(kt) * rows_pad + row] = (m == 0) ? 0.0f : exp2_clamped(shift);
    }
}

__global__ __launch_bounds__(256) void quantize_bf16_transpose_kn_to_nk_k32_kernel(
    const uint16_t* __restrict__ in_kn_bf16,
    half* __restrict__ out_nk_fp16,
    float* __restrict__ out_scales,
    int K, int N, int K_pad, int N_pad) {

    __shared__ uint16_t tile_bf16[32][33];
    __shared__ half tile_fp16[32][33];

    const int grid_n = N_pad / 32;
    const int bn = static_cast<int>(blockIdx.x % static_cast<unsigned int>(grid_n));
    const int bk = static_cast<int>(blockIdx.x / static_cast<unsigned int>(grid_n));
    const int tx = threadIdx.x & 31;
    const int ty = threadIdx.x >> 5;

    const int n_col = bn * 32 + tx;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int k_local = ty + i * 8;
        int k_row = bk * 32 + k_local;
        uint16_t val = (k_row < K && n_col < N) ? in_kn_bf16[static_cast<size_t>(k_row) * N + n_col] : 0u;
        tile_bf16[k_local][tx] = val;
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int n_local = ty + i * 8;
        int n_out = bn * 32 + n_local;
        uint16_t raw = tile_bf16[tx][n_local];
        uint16_t m = static_cast<uint16_t>(raw & 0x7FFFu);
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            m = max(m, __shfl_xor_sync(0xffffffffu, m, mask));
        }
        int shift = compute_vec_shift(m);
        float inv_s = exp2_clamped(-shift);
        tile_fp16[n_local][tx] = __float2half_rn(bf16_bits_to_f32(raw) * inv_s);
        if (tx == 0 && n_out < N_pad) {
            out_scales[static_cast<size_t>(bk) * N_pad + n_out] = (m == 0) ? 0.0f : exp2_clamped(shift);
        }
    }
    __syncthreads();

    const int k_out = bk * 32 + tx;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int n_local = ty + i * 8;
        int n_out = bn * 32 + n_local;
        if (n_out < N_pad && k_out < K_pad) {
            out_nk_fp16[static_cast<size_t>(n_out) * K_pad + k_out] = tile_fp16[n_local][tx];
        }
    }
}

template <int BM, int BN, int WM, int WN, int THREADS, int MIN_BLOCKS, bool OUT_FP32>
__global__ __launch_bounds__(THREADS, MIN_BLOCKS) void sm75_pre_vec32_nt_kernel(
    const half* __restrict__ A_fp16,
    const half* __restrict__ B_nk_fp16,
    const float* __restrict__ scale_A,
    const float* __restrict__ scale_B,
    void* __restrict__ C,
    int M, int N, int M_pad, int N_pad, int K_pad,
    int grid_m, int grid_n) {

    constexpr int WARPS_N = BN / WN;
    constexpr int M_TILES = WM / 16;
    constexpr int N_SUBGROUPS = WN / 16;
    constexpr int A_PASSES = (BM * BK) / (THREADS * 8);
    constexpr int B_PASSES = (BN * BK) / (THREADS * 8);

    extern __shared__ char smem_raw[];
    half* smem_A = reinterpret_cast<half*>(smem_raw);
    half* smem_B = smem_A + 2 * BM * BK;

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
    uint4 ldg_a[A_PASSES];
    uint4 ldg_b[B_PASSES];

    auto issue_loads = [&](int k_base) {
        const int col = (tid & 3) * 8;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = cta_m + p * (THREADS / 4) + (tid >> 2);
            ldg_a[p] = *reinterpret_cast<const uint4*>(A_fp16 + static_cast<size_t>(row_a) * K_pad + k_base + col);
        }
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            int row_b = cta_n + p * (THREADS / 4) + (tid >> 2);
            ldg_b[p] = *reinterpret_cast<const uint4*>(B_nk_fp16 + static_cast<size_t>(row_b) * K_pad + k_base + col);
        }
    };

    auto commit_stage = [&](int stage) {
        half* sA_ptr = smem_A + stage * BM * BK;
        half* sB_ptr = smem_B + stage * BN * BK;
        const int col = (tid & 3) * 8;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * (THREADS / 4) + (tid >> 2);
            *reinterpret_cast<uint4*>(sA_ptr + swiz32_offset(row_a, col)) = ldg_a[p];
        }
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            int row_b = p * (THREADS / 4) + (tid >> 2);
            *reinterpret_cast<uint4*>(sB_ptr + swiz32_offset(row_b, col)) = ldg_b[p];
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
            issue_loads((kt + 1) * BK);
        }

        const half* sA_cur = smem_A + cur_stage * BM * BK;
        const half* sB_cur = smem_B + cur_stage * BN * BK;
        const float* scA_kt = scale_A + static_cast<size_t>(kt) * M_pad + cta_m;
        const float* scB_kt = scale_B + static_cast<size_t>(kt) * N_pad + cta_n;

        float sa_vals[M_TILES][2];
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            sa_vals[mi][0] = __ldg(scA_kt + warp_m + mi * 16 + group_id);
            sa_vals[mi][1] = __ldg(scA_kt + warp_m + mi * 16 + group_id + 8);
        }

        #pragma unroll
        for (int nsg = 0; nsg < N_SUBGROUPS; ++nsg) {
            float tmp[M_TILES][2][4];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t a_frag[M_TILES][2];
                #pragma unroll
                for (int mg = 0; mg < M_TILES / 2; ++mg) {
                    uint32_t r[4];
                    ldmatrix_x4(r, sA_cur + swiz32_offset(warp_m + mg * 32 + lane, kk * 8));
                    a_frag[mg * 2 + 0][0] = r[0];
                    a_frag[mg * 2 + 0][1] = r[1];
                    a_frag[mg * 2 + 1][0] = r[2];
                    a_frag[mg * 2 + 1][1] = r[3];
                }
                uint32_t b_frag[2];
                ldmatrix_x2(b_frag, sB_cur + swiz32_offset(warp_n + nsg * 16 + (lane & 15), kk * 8));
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
            for (int ni = 0; ni < 2; ++ni) {
                int col0 = warp_n + nsg * 16 + ni * 8 + tid_in_grp * 2;
                float sb0 = __ldg(scB_kt + col0);
                float sb1 = __ldg(scB_kt + col0 + 1);
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    acc[mi][nsg * 2 + ni][0] += rescale_pow2_pair(tmp[mi][ni][0], sa_vals[mi][0], sb0);
                    acc[mi][nsg * 2 + ni][1] += rescale_pow2_pair(tmp[mi][ni][1], sa_vals[mi][0], sb1);
                    acc[mi][nsg * 2 + ni][2] += rescale_pow2_pair(tmp[mi][ni][2], sa_vals[mi][1], sb0);
                    acc[mi][nsg * 2 + ni][3] += rescale_pow2_pair(tmp[mi][ni][3], sa_vals[mi][1], sb1);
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
            float v0 = acc[mi][ni][0];
            float v1 = acc[mi][ni][1];
            float v2 = acc[mi][ni][2];
            float v3 = acc[mi][ni][3];
            if constexpr (OUT_FP32) {
                float* C_f32 = static_cast<float*>(C);
                if (out_r0 < M) {
                    if ((N & 1) == 0 && out_c0 + 1 < N) {
                        *reinterpret_cast<float2*>(C_f32 + static_cast<size_t>(out_r0) * N + out_c0) = make_float2(v0, v1);
                    } else {
                        if (out_c0 < N) C_f32[static_cast<size_t>(out_r0) * N + out_c0] = v0;
                        if (out_c0 + 1 < N) C_f32[static_cast<size_t>(out_r0) * N + out_c0 + 1] = v1;
                    }
                }
                if (out_r1 < M) {
                    if ((N & 1) == 0 && out_c0 + 1 < N) {
                        *reinterpret_cast<float2*>(C_f32 + static_cast<size_t>(out_r1) * N + out_c0) = make_float2(v2, v3);
                    } else {
                        if (out_c0 < N) C_f32[static_cast<size_t>(out_r1) * N + out_c0] = v2;
                        if (out_c0 + 1 < N) C_f32[static_cast<size_t>(out_r1) * N + out_c0 + 1] = v3;
                    }
                }
            } else {
                __nv_bfloat16* C_bf16 = static_cast<__nv_bfloat16*>(C);
                if (out_r0 < M) {
                    if ((N & 1) == 0 && out_c0 + 1 < N) {
                        *reinterpret_cast<__nv_bfloat162*>(C_bf16 + static_cast<size_t>(out_r0) * N + out_c0) = __floats2bfloat162_rn(v0, v1);
                    } else {
                        if (out_c0 < N) C_bf16[static_cast<size_t>(out_r0) * N + out_c0] = __float2bfloat16_rn(v0);
                        if (out_c0 + 1 < N) C_bf16[static_cast<size_t>(out_r0) * N + out_c0 + 1] = __float2bfloat16_rn(v1);
                    }
                }
                if (out_r1 < M) {
                    if ((N & 1) == 0 && out_c0 + 1 < N) {
                        *reinterpret_cast<__nv_bfloat162*>(C_bf16 + static_cast<size_t>(out_r1) * N + out_c0) = __floats2bfloat162_rn(v2, v3);
                    } else {
                        if (out_c0 < N) C_bf16[static_cast<size_t>(out_r1) * N + out_c0] = __float2bfloat16_rn(v2);
                        if (out_c0 + 1 < N) C_bf16[static_cast<size_t>(out_r1) * N + out_c0 + 1] = __float2bfloat16_rn(v3);
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(256) void quantize_bf16_rowscale_kernel(
    const uint16_t* __restrict__ in_bf16,
    half* __restrict__ out_fp16,
    float* __restrict__ row_scales,
    int rows, int cols, bool aligned8) {

    __shared__ uint16_t warp_max[8];
    __shared__ float s_inv;
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const int tid = threadIdx.x;
    const uint16_t* r_in = in_bf16 + static_cast<size_t>(row) * cols;
    half* r_out = out_fp16 + static_cast<size_t>(row) * cols;

    uint16_t m = 0;
    if (aligned8) {
        for (int c = tid * 8; c < cols; c += 256 * 8) {
            Bf16Vec8 v = *reinterpret_cast<const Bf16Vec8*>(r_in + c);
            m = max(m, vec8_max_abs(v));
        }
    } else {
        for (int c = tid; c < cols; c += 256) {
            m = max(m, static_cast<uint16_t>(r_in[c] & 0x7FFFu));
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
        uint16_t gm = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            gm = max(gm, warp_max[w]);
        }
        int shift = compute_vec_shift(gm);
        row_scales[row] = (gm == 0) ? 0.0f : exp2_clamped(shift);
        s_inv = exp2_clamped(-shift);
    }
    __syncthreads();
    float inv_s = s_inv;
    if (aligned8) {
        for (int c = tid * 8; c < cols; c += 256 * 8) {
            Bf16Vec8 v = *reinterpret_cast<const Bf16Vec8*>(r_in + c);
            *reinterpret_cast<uint4*>(r_out + c) = convert_vec8_scaled(v, inv_s);
        }
    } else {
        for (int c = tid; c < cols; c += 256) {
            r_out[c] = __float2half_rn(bf16_bits_to_f32(r_in[c]) * inv_s);
        }
    }
}

__global__ __launch_bounds__(256) void colmax_bf16_kn_kernel(
    const uint16_t* __restrict__ in_kn,
    uint32_t* __restrict__ col_max_u32,
    int K, int N) {
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) {
        return;
    }
    uint16_t m = 0;
    for (int k = blockIdx.y; k < K; k += gridDim.y) {
        uint16_t raw = in_kn[static_cast<size_t>(k) * N + n];
        m = max(m, static_cast<uint16_t>(raw & 0x7FFFu));
    }
    atomicMax(&col_max_u32[n], static_cast<uint32_t>(m));
}

__global__ __launch_bounds__(256) void finalize_colscale_kernel(
    const uint32_t* __restrict__ col_max_u32,
    float* __restrict__ col_scales,
    float* __restrict__ col_inv_scales,
    int N) {
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) {
        return;
    }
    uint16_t m = static_cast<uint16_t>(col_max_u32[n]);
    int shift = compute_vec_shift(m);
    col_scales[n] = (m == 0) ? 0.0f : exp2_clamped(shift);
    col_inv_scales[n] = exp2_clamped(-shift);
}

__global__ __launch_bounds__(256) void scale_bf16_kn_cols_kernel(
    const uint16_t* __restrict__ in_kn,
    const float* __restrict__ col_inv_scales,
    half* __restrict__ out_kn,
    int K, int N) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(K) * N;
    if (idx >= total) {
        return;
    }
    const int n = static_cast<int>(idx % N);
    out_kn[idx] = __float2half_rn(bf16_bits_to_f32(in_kn[idx]) * __ldg(col_inv_scales + n));
}

template <bool OUT_FP32>
__global__ __launch_bounds__(256) void rescale_rowcol_epilogue_kernel(
    const float* __restrict__ in_f32,
    const float* __restrict__ sA,
    const float* __restrict__ sB,
    void* __restrict__ out_c,
    int M, int N) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * N;
    if (idx >= total) {
        return;
    }
    const int r = static_cast<int>(idx / N);
    const int c = static_cast<int>(idx % N);
    float v = rescale_pow2_pair(in_f32[idx], __ldg(sA + r), __ldg(sB + c));
    if constexpr (OUT_FP32) {
        static_cast<float*>(out_c)[idx] = v;
    } else {
        static_cast<__nv_bfloat16*>(out_c)[idx] = __float2bfloat16_rn(v);
    }
}

template <int BM, int BN, int WM, int WN, int THREADS, bool TRANSPOSE_B, bool OUT_FP32>
__global__ __launch_bounds__(THREADS) void sm75_bf16_tc_vec32_kernel(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    void* __restrict__ C,
    int M, int N, int K,
    int grid_m, int grid_n,
    bool aligned_a, bool aligned_b) {

    constexpr int NUM_WARPS = THREADS / 32;
    constexpr int WARPS_N = BN / WN;
    constexpr int M_TILES = WM / 16;
    constexpr int N_GROUPS = WN / 32;
    constexpr int A_PASSES = (BM * BK) / (THREADS * 8);
    constexpr int B_PASSES = (BN * BK) / (THREADS * 8);
    constexpr int NN_THREADS_PER_K = BN / 8;
    constexpr int NN_K_PER_PASS = THREADS / NN_THREADS_PER_K;

    extern __shared__ char smem_raw[];
    half* smem_A = reinterpret_cast<half*>(smem_raw);
    half* smem_B = smem_A + 2 * BM * BK;
    float* smem_sA = reinterpret_cast<float*>(smem_B + 2 * BN * BK);
    float* smem_sB = smem_sA + 2 * BM;
    float* smem_inv_sB = smem_sB + 2 * BN;
    uint16_t* smem_warp_col_max = reinterpret_cast<uint16_t*>(smem_inv_sB + BN);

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

    float acc[M_TILES][N_GROUPS * 4][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N_GROUPS * 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const int num_k_tiles = (K + BK - 1) / BK;

    Bf16Vec8 ldg_a[A_PASSES];
    Bf16Vec8 ldg_b[B_PASSES];

    auto issue_loads = [&](int k_base) {
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * (THREADS / 4) + (tid >> 2);
            int col_a = (tid & 3) * 8;
            ldg_a[p] = load_bf16_vec8(A, cta_m + row_a, k_base + col_a, M, K, aligned_a);
        }
        if constexpr (TRANSPOSE_B) {
            #pragma unroll
            for (int p = 0; p < B_PASSES; ++p) {
                int row_b = p * (THREADS / 4) + (tid >> 2);
                int col_b = (tid & 3) * 8;
                ldg_b[p] = load_bf16_vec8(B, cta_n + row_b, k_base + col_b, N, K, aligned_b);
            }
        } else {
            #pragma unroll
            for (int p = 0; p < B_PASSES; ++p) {
                int row_k = p * NN_K_PER_PASS + (tid / NN_THREADS_PER_K);
                int col_n = (tid % NN_THREADS_PER_K) * 8;
                ldg_b[p] = load_bf16_vec8(B, k_base + row_k, cta_n + col_n, K, N, aligned_b);
            }
        }
    };

    auto commit_stage = [&](int stage) {
        half* sA_ptr = smem_A + stage * BM * BK;
        half* sB_ptr = smem_B + stage * BN * BK;
        float* scA_ptr = smem_sA + stage * BM;
        float* scB_ptr = smem_sB + stage * BN;

        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * (THREADS / 4) + (tid >> 2);
            int col_a = (tid & 3) * 8;
            uint16_t m = vec8_max_abs(ldg_a[p]);
            m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
            int shift = compute_vec_shift(m);
            float inv_s = exp2_clamped(-shift);
            uint4 packed = convert_vec8_scaled(ldg_a[p], inv_s);
            *reinterpret_cast<uint4*>(sA_ptr + swiz32_offset(row_a, col_a)) = packed;
            if ((tid & 3) == 0) {
                scA_ptr[row_a] = (m == 0) ? 0.0f : exp2_clamped(shift);
            }
        }

        if constexpr (TRANSPOSE_B) {
            #pragma unroll
            for (int p = 0; p < B_PASSES; ++p) {
                int row_b = p * (THREADS / 4) + (tid >> 2);
                int col_b = (tid & 3) * 8;
                uint16_t m = vec8_max_abs(ldg_b[p]);
                m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
                m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
                int shift = compute_vec_shift(m);
                float inv_s = exp2_clamped(-shift);
                uint4 packed = convert_vec8_scaled(ldg_b[p], inv_s);
                *reinterpret_cast<uint4*>(sB_ptr + swiz32_offset(row_b, col_b)) = packed;
                if ((tid & 3) == 0) {
                    scB_ptr[row_b] = (m == 0) ? 0.0f : exp2_clamped(shift);
                }
            }
        } else {
            uint16_t col_max[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                uint16_t v = static_cast<uint16_t>(ldg_b[0].u[c] & 0x7FFFu);
                #pragma unroll
                for (int p = 1; p < B_PASSES; ++p) {
                    v = max(v, static_cast<uint16_t>(ldg_b[p].u[c] & 0x7FFFu));
                }
                if constexpr (NN_THREADS_PER_K <= 16) {
                    v = max(v, __shfl_xor_sync(0xffffffffu, v, 16));
                }
                if constexpr (NN_THREADS_PER_K <= 8) {
                    v = max(v, __shfl_xor_sync(0xffffffffu, v, 8));
                }
                col_max[c] = v;
            }
            if (lane < NN_THREADS_PER_K) {
                int col_n = lane * 8;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    smem_warp_col_max[warp_id * BN + col_n + c] = col_max[c];
                }
            }
            __syncthreads();
            if (tid < BN) {
                uint16_t m = smem_warp_col_max[tid];
                #pragma unroll
                for (int w = 1; w < NUM_WARPS; ++w) {
                    m = max(m, smem_warp_col_max[w * BN + tid]);
                }
                int shift = compute_vec_shift(m);
                scB_ptr[tid] = (m == 0) ? 0.0f : exp2_clamped(shift);
                smem_inv_sB[tid] = exp2_clamped(-shift);
            }
            __syncthreads();
            int col_n = (tid % NN_THREADS_PER_K) * 8;
            float inv_cols[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                inv_cols[c] = smem_inv_sB[col_n + c];
            }
            #pragma unroll
            for (int p = 0; p < B_PASSES; ++p) {
                int row_k = p * NN_K_PER_PASS + (tid / NN_THREADS_PER_K);
                uint4 packed = convert_vec8_per_col_scaled(ldg_b[p], inv_cols);
                *reinterpret_cast<uint4*>(sB_ptr + swiz_kn_offset<BN>(row_k, col_n)) = packed;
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
            issue_loads((kt + 1) * BK);
        }

        const half* sA_cur = smem_A + cur_stage * BM * BK;
        const half* sB_cur = smem_B + cur_stage * BN * BK;
        const float* scA_cur = smem_sA + cur_stage * BM;
        const float* scB_cur = smem_sB + cur_stage * BN;

        uint32_t a_frag[4][M_TILES][2];
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            #pragma unroll
            for (int mg = 0; mg < M_TILES / 2; ++mg) {
                uint32_t r[4];
                ldmatrix_x4(r, sA_cur + swiz32_offset(warp_m + mg * 32 + lane, kk * 8));
                a_frag[kk][mg * 2 + 0][0] = r[0];
                a_frag[kk][mg * 2 + 0][1] = r[1];
                a_frag[kk][mg * 2 + 1][0] = r[2];
                a_frag[kk][mg * 2 + 1][1] = r[3];
            }
        }

        float sa_vals[M_TILES][2];
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            sa_vals[mi][0] = scA_cur[warp_m + mi * 16 + group_id];
            sa_vals[mi][1] = scA_cur[warp_m + mi * 16 + group_id + 8];
        }

        #pragma unroll
        for (int ng = 0; ng < N_GROUPS; ++ng) {
            float tmp[M_TILES][4][4];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t b_frag[4];
                if constexpr (TRANSPOSE_B) {
                    ldmatrix_x4(b_frag, sB_cur + swiz32_offset(warp_n + ng * 32 + lane, kk * 8));
                } else {
                    int sub_m = lane >> 3;
                    int sub_k = lane & 7;
                    ldmatrix_x4_trans(b_frag, sB_cur + swiz_kn_offset<BN>(kk * 8 + sub_k, warp_n + ng * 32 + sub_m * 8));
                }
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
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
            for (int ni = 0; ni < 4; ++ni) {
                int col0 = warp_n + ng * 32 + ni * 8 + tid_in_grp * 2;
                float sb0 = scB_cur[col0];
                float sb1 = scB_cur[col0 + 1];
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    acc[mi][ng * 4 + ni][0] += rescale_pow2_pair(tmp[mi][ni][0], sa_vals[mi][0], sb0);
                    acc[mi][ng * 4 + ni][1] += rescale_pow2_pair(tmp[mi][ni][1], sa_vals[mi][0], sb1);
                    acc[mi][ng * 4 + ni][2] += rescale_pow2_pair(tmp[mi][ni][2], sa_vals[mi][1], sb0);
                    acc[mi][ng * 4 + ni][3] += rescale_pow2_pair(tmp[mi][ni][3], sa_vals[mi][1], sb1);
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
        for (int ni = 0; ni < N_GROUPS * 4; ++ni) {
            int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
            float v0 = acc[mi][ni][0];
            float v1 = acc[mi][ni][1];
            float v2 = acc[mi][ni][2];
            float v3 = acc[mi][ni][3];
            if constexpr (OUT_FP32) {
                float* C_f32 = static_cast<float*>(C);
                if (out_r0 < M) {
                    if ((N & 1) == 0 && out_c0 + 1 < N) {
                        *reinterpret_cast<float2*>(C_f32 + static_cast<size_t>(out_r0) * N + out_c0) = make_float2(v0, v1);
                    } else {
                        if (out_c0 < N) C_f32[static_cast<size_t>(out_r0) * N + out_c0] = v0;
                        if (out_c0 + 1 < N) C_f32[static_cast<size_t>(out_r0) * N + out_c0 + 1] = v1;
                    }
                }
                if (out_r1 < M) {
                    if ((N & 1) == 0 && out_c0 + 1 < N) {
                        *reinterpret_cast<float2*>(C_f32 + static_cast<size_t>(out_r1) * N + out_c0) = make_float2(v2, v3);
                    } else {
                        if (out_c0 < N) C_f32[static_cast<size_t>(out_r1) * N + out_c0] = v2;
                        if (out_c0 + 1 < N) C_f32[static_cast<size_t>(out_r1) * N + out_c0 + 1] = v3;
                    }
                }
            } else {
                __nv_bfloat16* C_bf16 = static_cast<__nv_bfloat16*>(C);
                if (out_r0 < M) {
                    if ((N & 1) == 0 && out_c0 + 1 < N) {
                        *reinterpret_cast<__nv_bfloat162*>(C_bf16 + static_cast<size_t>(out_r0) * N + out_c0) = __floats2bfloat162_rn(v0, v1);
                    } else {
                        if (out_c0 < N) C_bf16[static_cast<size_t>(out_r0) * N + out_c0] = __float2bfloat16_rn(v0);
                        if (out_c0 + 1 < N) C_bf16[static_cast<size_t>(out_r0) * N + out_c0 + 1] = __float2bfloat16_rn(v1);
                    }
                }
                if (out_r1 < M) {
                    if ((N & 1) == 0 && out_c0 + 1 < N) {
                        *reinterpret_cast<__nv_bfloat162*>(C_bf16 + static_cast<size_t>(out_r1) * N + out_c0) = __floats2bfloat162_rn(v2, v3);
                    } else {
                        if (out_c0 < N) C_bf16[static_cast<size_t>(out_r1) * N + out_c0] = __float2bfloat16_rn(v2);
                        if (out_c0 + 1 < N) C_bf16[static_cast<size_t>(out_r1) * N + out_c0 + 1] = __float2bfloat16_rn(v3);
                    }
                }
            }
        }
    }
}

template <int BM, int BN, int WM, int WN, int THREADS, bool TRANSPOSE_B, bool OUT_FP32>
__global__ __launch_bounds__(THREADS) void sm75_bf16_tc_tile_kernel(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    void* __restrict__ C,
    int M, int N, int K,
    int grid_m, int grid_n,
    bool aligned_a, bool aligned_b) {

    constexpr int NUM_WARPS = THREADS / 32;
    constexpr int WARPS_N = BN / WN;
    constexpr int M_TILES = WM / 16;
    constexpr int N_GROUPS = WN / 32;
    constexpr int A_PASSES = (BM * BK) / (THREADS * 8);
    constexpr int B_PASSES = (BN * BK) / (THREADS * 8);
    constexpr int NN_THREADS_PER_K = BN / 8;
    constexpr int NN_K_PER_PASS = THREADS / NN_THREADS_PER_K;

    extern __shared__ char smem_raw[];
    half* smem_A = reinterpret_cast<half*>(smem_raw);
    half* smem_B = smem_A + 2 * BM * BK;
    int* smem_tile_exp = reinterpret_cast<int*>(smem_B + 2 * BN * BK);
    int* smem_tile_zero = smem_tile_exp + 2;
    uint32_t* smem_warp_max = reinterpret_cast<uint32_t*>(smem_tile_zero + 2);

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

    float acc[M_TILES][N_GROUPS * 4][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N_GROUPS * 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const int num_k_tiles = (K + BK - 1) / BK;

    Bf16Vec8 ldg_a[A_PASSES];
    Bf16Vec8 ldg_b[B_PASSES];

    auto issue_loads = [&](int k_base) {
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * (THREADS / 4) + (tid >> 2);
            int col_a = (tid & 3) * 8;
            ldg_a[p] = load_bf16_vec8(A, cta_m + row_a, k_base + col_a, M, K, aligned_a);
        }
        if constexpr (TRANSPOSE_B) {
            #pragma unroll
            for (int p = 0; p < B_PASSES; ++p) {
                int row_b = p * (THREADS / 4) + (tid >> 2);
                int col_b = (tid & 3) * 8;
                ldg_b[p] = load_bf16_vec8(B, cta_n + row_b, k_base + col_b, N, K, aligned_b);
            }
        } else {
            #pragma unroll
            for (int p = 0; p < B_PASSES; ++p) {
                int row_k = p * NN_K_PER_PASS + (tid / NN_THREADS_PER_K);
                int col_n = (tid % NN_THREADS_PER_K) * 8;
                ldg_b[p] = load_bf16_vec8(B, k_base + row_k, cta_n + col_n, K, N, aligned_b);
            }
        }
    };

    auto commit_stage = [&](int stage) {
        half* sA_ptr = smem_A + stage * BM * BK;
        half* sB_ptr = smem_B + stage * BN * BK;

        uint16_t max_a = 0;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            max_a = max(max_a, vec8_max_abs(ldg_a[p]));
        }
        uint16_t max_b = 0;
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            max_b = max(max_b, vec8_max_abs(ldg_b[p]));
        }

        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            max_a = max(max_a, __shfl_xor_sync(0xffffffffu, max_a, mask));
            max_b = max(max_b, __shfl_xor_sync(0xffffffffu, max_b, mask));
        }
        if (lane == 0) {
            smem_warp_max[warp_id] = static_cast<uint32_t>(max_a) | (static_cast<uint32_t>(max_b) << 16);
        }
        __syncthreads();

        uint16_t ga = 0, gb = 0;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            uint32_t packed = smem_warp_max[w];
            ga = max(ga, static_cast<uint16_t>(packed & 0xFFFFu));
            gb = max(gb, static_cast<uint16_t>(packed >> 16));
        }
        int sa = compute_tile_shift(ga);
        int sb = compute_tile_shift(gb);
        if (tid == 0) {
            smem_tile_exp[stage] = sa + sb;
            smem_tile_zero[stage] = (ga == 0 || gb == 0) ? 1 : 0;
        }
        float inv_sa = exp2_clamped(-sa);
        float inv_sb = exp2_clamped(-sb);

        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * (THREADS / 4) + (tid >> 2);
            int col_a = (tid & 3) * 8;
            *reinterpret_cast<uint4*>(sA_ptr + swiz32_offset(row_a, col_a)) = convert_vec8_scaled(ldg_a[p], inv_sa);
        }
        if constexpr (TRANSPOSE_B) {
            #pragma unroll
            for (int p = 0; p < B_PASSES; ++p) {
                int row_b = p * (THREADS / 4) + (tid >> 2);
                int col_b = (tid & 3) * 8;
                *reinterpret_cast<uint4*>(sB_ptr + swiz32_offset(row_b, col_b)) = convert_vec8_scaled(ldg_b[p], inv_sb);
            }
        } else {
            #pragma unroll
            for (int p = 0; p < B_PASSES; ++p) {
                int row_k = p * NN_K_PER_PASS + (tid / NN_THREADS_PER_K);
                int col_n = (tid % NN_THREADS_PER_K) * 8;
                *reinterpret_cast<uint4*>(sB_ptr + swiz_kn_offset<BN>(row_k, col_n)) = convert_vec8_scaled(ldg_b[p], inv_sb);
            }
        }
    };

    issue_loads(0);
    commit_stage(0);
    __syncthreads();

    bool has_acc = false;
    int e_acc = 0;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur_stage = kt & 1;
        if (kt + 1 < num_k_tiles) {
            issue_loads((kt + 1) * BK);
        }

        if (smem_tile_zero[cur_stage] == 0) {
            const half* sA_cur = smem_A + cur_stage * BM * BK;
            const half* sB_cur = smem_B + cur_stage * BN * BK;
            const int e_tile = smem_tile_exp[cur_stage];

            bool direct_acc = true;
            if (!has_acc) {
                e_acc = e_tile;
                has_acc = true;
            } else if (e_tile != e_acc) {
                int diff = e_acc - e_tile;
                if (e_tile > e_acc || (diff <= 32 && e_acc <= 80)) {
                    float rescale = exp2_clamped(diff);
                    #pragma unroll
                    for (int mi = 0; mi < M_TILES; ++mi) {
                        #pragma unroll
                        for (int ni = 0; ni < N_GROUPS * 4; ++ni) {
                            acc[mi][ni][0] *= rescale;
                            acc[mi][ni][1] *= rescale;
                            acc[mi][ni][2] *= rescale;
                            acc[mi][ni][3] *= rescale;
                        }
                    }
                    e_acc = e_tile;
                } else {
                    direct_acc = false;
                }
            }

            if (direct_acc) {
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint32_t a_frag[M_TILES][2];
                    #pragma unroll
                    for (int mg = 0; mg < M_TILES / 2; ++mg) {
                        uint32_t r[4];
                        ldmatrix_x4(r, sA_cur + swiz32_offset(warp_m + mg * 32 + lane, kk * 8));
                        a_frag[mg * 2 + 0][0] = r[0];
                        a_frag[mg * 2 + 0][1] = r[1];
                        a_frag[mg * 2 + 1][0] = r[2];
                        a_frag[mg * 2 + 1][1] = r[3];
                    }
                    #pragma unroll
                    for (int ng = 0; ng < N_GROUPS; ++ng) {
                        uint32_t b_frag[4];
                        if constexpr (TRANSPOSE_B) {
                            ldmatrix_x4(b_frag, sB_cur + swiz32_offset(warp_n + ng * 32 + lane, kk * 8));
                        } else {
                            int sub_m = lane >> 3;
                            int sub_k = lane & 7;
                            ldmatrix_x4_trans(b_frag, sB_cur + swiz_kn_offset<BN>(kk * 8 + sub_k, warp_n + ng * 32 + sub_m * 8));
                        }
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi) {
                            #pragma unroll
                            for (int ni = 0; ni < 4; ++ni) {
                                mma_m16n8k8_f32(
                                    acc[mi][ng * 4 + ni],
                                    a_frag[mi][0], a_frag[mi][1],
                                    b_frag[ni],
                                    acc[mi][ng * 4 + ni]);
                            }
                        }
                    }
                }
            } else {
                float rel_scale = exp2_clamped(e_tile - e_acc);
                uint32_t a_all[4][M_TILES][2];
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    #pragma unroll
                    for (int mg = 0; mg < M_TILES / 2; ++mg) {
                        uint32_t r[4];
                        ldmatrix_x4(r, sA_cur + swiz32_offset(warp_m + mg * 32 + lane, kk * 8));
                        a_all[kk][mg * 2 + 0][0] = r[0];
                        a_all[kk][mg * 2 + 0][1] = r[1];
                        a_all[kk][mg * 2 + 1][0] = r[2];
                        a_all[kk][mg * 2 + 1][1] = r[3];
                    }
                }
                #pragma unroll
                for (int ng = 0; ng < N_GROUPS; ++ng) {
                    uint32_t b_all[4][4];
                    #pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        if constexpr (TRANSPOSE_B) {
                            ldmatrix_x4(b_all[kk], sB_cur + swiz32_offset(warp_n + ng * 32 + lane, kk * 8));
                        } else {
                            int sub_m = lane >> 3;
                            int sub_k = lane & 7;
                            ldmatrix_x4_trans(b_all[kk], sB_cur + swiz_kn_offset<BN>(kk * 8 + sub_k, warp_n + ng * 32 + sub_m * 8));
                        }
                    }
                    #pragma unroll
                    for (int mi = 0; mi < M_TILES; ++mi) {
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            #pragma unroll
                            for (int kk = 0; kk < 4; ++kk) {
                                mma_m16n8k8_f32(tmp, a_all[kk][mi][0], a_all[kk][mi][1], b_all[kk][ni], tmp);
                            }
                            acc[mi][ng * 4 + ni][0] = fmaf(tmp[0], rel_scale, acc[mi][ng * 4 + ni][0]);
                            acc[mi][ng * 4 + ni][1] = fmaf(tmp[1], rel_scale, acc[mi][ng * 4 + ni][1]);
                            acc[mi][ng * 4 + ni][2] = fmaf(tmp[2], rel_scale, acc[mi][ng * 4 + ni][2]);
                            acc[mi][ng * 4 + ni][3] = fmaf(tmp[3], rel_scale, acc[mi][ng * 4 + ni][3]);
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

    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const float final_scale = has_acc ? exp2_clamped(e_acc) : 0.0f;

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        int out_r0 = cta_m + warp_m + mi * 16 + group_id;
        int out_r1 = out_r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < N_GROUPS * 4; ++ni) {
            int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
            float v0 = acc[mi][ni][0] * final_scale;
            float v1 = acc[mi][ni][1] * final_scale;
            float v2 = acc[mi][ni][2] * final_scale;
            float v3 = acc[mi][ni][3] * final_scale;
            if constexpr (OUT_FP32) {
                float* C_f32 = static_cast<float*>(C);
                if (out_r0 < M) {
                    if ((N & 1) == 0 && out_c0 + 1 < N) {
                        *reinterpret_cast<float2*>(C_f32 + static_cast<size_t>(out_r0) * N + out_c0) = make_float2(v0, v1);
                    } else {
                        if (out_c0 < N) C_f32[static_cast<size_t>(out_r0) * N + out_c0] = v0;
                        if (out_c0 + 1 < N) C_f32[static_cast<size_t>(out_r0) * N + out_c0 + 1] = v1;
                    }
                }
                if (out_r1 < M) {
                    if ((N & 1) == 0 && out_c0 + 1 < N) {
                        *reinterpret_cast<float2*>(C_f32 + static_cast<size_t>(out_r1) * N + out_c0) = make_float2(v2, v3);
                    } else {
                        if (out_c0 < N) C_f32[static_cast<size_t>(out_r1) * N + out_c0] = v2;
                        if (out_c0 + 1 < N) C_f32[static_cast<size_t>(out_r1) * N + out_c0 + 1] = v3;
                    }
                }
            } else {
                __nv_bfloat16* C_bf16 = static_cast<__nv_bfloat16*>(C);
                if (out_r0 < M) {
                    if ((N & 1) == 0 && out_c0 + 1 < N) {
                        *reinterpret_cast<__nv_bfloat162*>(C_bf16 + static_cast<size_t>(out_r0) * N + out_c0) = __floats2bfloat162_rn(v0, v1);
                    } else {
                        if (out_c0 < N) C_bf16[static_cast<size_t>(out_r0) * N + out_c0] = __float2bfloat16_rn(v0);
                        if (out_c0 + 1 < N) C_bf16[static_cast<size_t>(out_r0) * N + out_c0 + 1] = __float2bfloat16_rn(v1);
                    }
                }
                if (out_r1 < M) {
                    if ((N & 1) == 0 && out_c0 + 1 < N) {
                        *reinterpret_cast<__nv_bfloat162*>(C_bf16 + static_cast<size_t>(out_r1) * N + out_c0) = __floats2bfloat162_rn(v2, v3);
                    } else {
                        if (out_c0 < N) C_bf16[static_cast<size_t>(out_r1) * N + out_c0] = __float2bfloat16_rn(v2);
                        if (out_c0 + 1 < N) C_bf16[static_cast<size_t>(out_r1) * N + out_c0 + 1] = __float2bfloat16_rn(v3);
                    }
                }
            }
        }
    }
}

template <int BM, int BN, int WM, int WN, int THREADS, int MIN_BLOCKS, bool OUT_FP32>
void launch_pre_vec32_config(
    const half* A_fp16, const half* B_nk_fp16,
    const float* scale_A, const float* scale_B, void* C,
    int M, int N, int M_pad, int N_pad, int K_pad, cudaStream_t stream) {
    constexpr size_t smem_bytes = sizeof(half) * (2 * BM * BK + 2 * BN * BK);
    auto kernel = sm75_pre_vec32_nt_kernel<BM, BN, WM, WN, THREADS, MIN_BLOCKS, OUT_FP32>;
    if constexpr (smem_bytes > 49152) {
        TORCH_CHECK(
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)) == cudaSuccess,
            "cudaFuncSetAttribute failed for pre_vec32 dynamic shared memory");
    }
    int grid_m = M_pad / BM;
    int grid_n = N_pad / BN;
    int64_t grid_ctas = static_cast<int64_t>(grid_m) * grid_n;
    TORCH_CHECK(grid_ctas <= 2147483647LL, "pre_vec32 CTA grid exceeds CUDA maxGridSize.x");
    kernel<<<static_cast<unsigned int>(grid_ctas), THREADS, smem_bytes, stream>>>(
        A_fp16, B_nk_fp16, scale_A, scale_B, C, M, N, M_pad, N_pad, K_pad, grid_m, grid_n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<torch::Tensor, torch::Tensor> quantize_matrix_k32(
    const torch::Tensor& mat, bool is_kn_transpose, int row_align, cudaStream_t stream) {
    const uint16_t* ptr = reinterpret_cast<const uint16_t*>(mat.data_ptr<at::BFloat16>());
    if (!is_kn_transpose) {
        int rows = static_cast<int>(mat.size(0));
        int cols = static_cast<int>(mat.size(1));
        int rows_pad = ((rows + row_align - 1) / row_align) * row_align;
        int cols_pad = ((cols + BK - 1) / BK) * BK;
        int num_k_tiles = cols_pad / BK;
        auto fp16_t = torch::empty({static_cast<int64_t>(rows_pad), static_cast<int64_t>(cols_pad)}, mat.options().dtype(at::kHalf));
        auto scales_t = torch::empty({static_cast<int64_t>(num_k_tiles), static_cast<int64_t>(rows_pad)}, mat.options().dtype(at::kFloat));
        int64_t total_tiles = static_cast<int64_t>(rows_pad) * num_k_tiles;
        int64_t blocks64 = (total_tiles + 63) / 64;
        TORCH_CHECK(blocks64 <= 2147483647LL, "quantize_matrix_k32 grid exceeds CUDA maxGridSize.x");
        bool aligned8 = ((reinterpret_cast<uintptr_t>(ptr) % 16) == 0) && ((cols % 8) == 0);
        quantize_bf16_rowmajor_k32_kernel<<<static_cast<unsigned int>(blocks64), 256, 0, stream>>>(
            ptr, reinterpret_cast<half*>(fp16_t.data_ptr<at::Half>()), scales_t.data_ptr<float>(),
            rows, cols, rows_pad, cols_pad, aligned8);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {fp16_t, scales_t};
    } else {
        int K = static_cast<int>(mat.size(0));
        int N = static_cast<int>(mat.size(1));
        int N_pad = ((N + row_align - 1) / row_align) * row_align;
        int K_pad = ((K + BK - 1) / BK) * BK;
        int num_k_tiles = K_pad / BK;
        auto fp16_t = torch::empty({static_cast<int64_t>(N_pad), static_cast<int64_t>(K_pad)}, mat.options().dtype(at::kHalf));
        auto scales_t = torch::empty({static_cast<int64_t>(num_k_tiles), static_cast<int64_t>(N_pad)}, mat.options().dtype(at::kFloat));
        int64_t total_blocks = static_cast<int64_t>(N_pad / 32) * num_k_tiles;
        TORCH_CHECK(total_blocks <= 2147483647LL, "transpose quantize grid exceeds CUDA maxGridSize.x");
        quantize_bf16_transpose_kn_to_nk_k32_kernel<<<static_cast<unsigned int>(total_blocks), 256, 0, stream>>>(
            ptr, reinterpret_cast<half*>(fp16_t.data_ptr<at::Half>()), scales_t.data_ptr<float>(),
            K, N, K_pad, N_pad);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {fp16_t, scales_t};
    }
}

std::tuple<torch::Tensor, torch::Tensor> quantize_rowscale(
    const torch::Tensor& mat, cudaStream_t stream) {
    int rows = static_cast<int>(mat.size(0));
    int cols = static_cast<int>(mat.size(1));
    const uint16_t* ptr = reinterpret_cast<const uint16_t*>(mat.data_ptr<at::BFloat16>());
    auto fp16_t = torch::empty({rows, cols}, mat.options().dtype(at::kHalf));
    auto scales_t = torch::empty({rows}, mat.options().dtype(at::kFloat));
    bool aligned8 = ((reinterpret_cast<uintptr_t>(ptr) % 16) == 0) && ((cols % 8) == 0);
    quantize_bf16_rowscale_kernel<<<rows, 256, 0, stream>>>(
        ptr, reinterpret_cast<half*>(fp16_t.data_ptr<at::Half>()), scales_t.data_ptr<float>(),
        rows, cols, aligned8);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {fp16_t, scales_t};
}

std::tuple<torch::Tensor, torch::Tensor> quantize_colscale_kn(
    const torch::Tensor& mat_kn, cudaStream_t stream) {
    int K = static_cast<int>(mat_kn.size(0));
    int N = static_cast<int>(mat_kn.size(1));
    const uint16_t* ptr = reinterpret_cast<const uint16_t*>(mat_kn.data_ptr<at::BFloat16>());
    auto max_u32 = torch::zeros({N}, mat_kn.options().dtype(at::kUInt32));
    auto scales_t = torch::empty({N}, mat_kn.options().dtype(at::kFloat));
    auto inv_scales_t = torch::empty({N}, mat_kn.options().dtype(at::kFloat));
    auto fp16_t = torch::empty({K, N}, mat_kn.options().dtype(at::kHalf));

    int grid_n = (N + 255) / 256;
    int grid_k = std::min(32, std::max(1, (K + 63) / 64));
    colmax_bf16_kn_kernel<<<dim3(grid_n, grid_k), 256, 0, stream>>>(
        ptr, max_u32.data_ptr<uint32_t>(), K, N);
    finalize_colscale_kernel<<<grid_n, 256, 0, stream>>>(
        max_u32.data_ptr<uint32_t>(), scales_t.data_ptr<float>(), inv_scales_t.data_ptr<float>(), N);
    size_t total = static_cast<size_t>(K) * N;
    scale_bf16_kn_cols_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, stream>>>(
        ptr, inv_scales_t.data_ptr<float>(), reinterpret_cast<half*>(fp16_t.data_ptr<at::Half>()), K, N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {fp16_t, scales_t};
}

torch::Tensor run_rowcol_cublas_from_scaled(
    const torch::Tensor& a_fp16,
    const torch::Tensor& s_a,
    const torch::Tensor& b_fp16,
    const torch::Tensor& s_b,
    bool transpose_b,
    bool out_fp32,
    cudaStream_t stream) {
    const int M = static_cast<int>(a_fp16.size(0));
    const int K = static_cast<int>(a_fp16.size(1));
    const int N = transpose_b ? static_cast<int>(b_fp16.size(0)) : static_cast<int>(b_fp16.size(1));

    auto c_f32 = torch::empty({M, N}, a_fp16.options().dtype(at::kFloat));
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasStatus_t status;
    if (transpose_b) {
        status = cublasGemmEx(
            handle,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            b_fp16.data_ptr<at::Half>(), CUDA_R_16F, K,
            a_fp16.data_ptr<at::Half>(), CUDA_R_16F, K,
            &beta,
            c_f32.data_ptr<float>(), CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        status = cublasGemmEx(
            handle,
            CUBLAS_OP_N, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            b_fp16.data_ptr<at::Half>(), CUDA_R_16F, N,
            a_fp16.data_ptr<at::Half>(), CUDA_R_16F, K,
            &beta,
            c_f32.data_ptr<float>(), CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cublasGemmEx failed in rowcol_cublas");

    size_t total = static_cast<size_t>(M) * N;
    unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
    if (out_fp32) {
        rescale_rowcol_epilogue_kernel<true><<<blocks, 256, 0, stream>>>(
            c_f32.data_ptr<float>(), s_a.data_ptr<float>(), s_b.data_ptr<float>(),
            c_f32.data_ptr<float>(), M, N);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return c_f32;
    } else {
        auto c_bf16 = torch::empty({M, N}, a_fp16.options().dtype(at::kBFloat16));
        rescale_rowcol_epilogue_kernel<false><<<blocks, 256, 0, stream>>>(
            c_f32.data_ptr<float>(), s_a.data_ptr<float>(), s_b.data_ptr<float>(),
            c_bf16.data_ptr<at::BFloat16>(), M, N);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return c_bf16;
    }
}

torch::Tensor run_prescaled_vec32_from_scaled(
    const torch::Tensor& a_fp16,
    const torch::Tensor& s_a,
    const torch::Tensor& b_nk_fp16,
    const torch::Tensor& s_b,
    int M, int N,
    bool out_fp32,
    cudaStream_t stream) {
    const int M_pad = static_cast<int>(a_fp16.size(0));
    const int K_pad = static_cast<int>(a_fp16.size(1));
    const int N_pad = static_cast<int>(b_nk_fp16.size(0));
    auto out_options = a_fp16.options().dtype(out_fp32 ? at::kFloat : at::kBFloat16);
    auto c = torch::empty({M, N}, out_options);

    const half* a_ptr = reinterpret_cast<const half*>(a_fp16.data_ptr<at::Half>());
    const half* b_ptr = reinterpret_cast<const half*>(b_nk_fp16.data_ptr<at::Half>());
    const float* sa_ptr = s_a.data_ptr<float>();
    const float* sb_ptr = s_b.data_ptr<float>();

    if (out_fp32) {
        if (M <= 64) {
            launch_pre_vec32_config<64, 64, 32, 32, 128, 3, true>(
                a_ptr, b_ptr, sa_ptr, sb_ptr, c.data_ptr(), M, N, M_pad, N_pad, K_pad, stream);
        } else {
            launch_pre_vec32_config<128, 128, 32, 64, 256, 1, true>(
                a_ptr, b_ptr, sa_ptr, sb_ptr, c.data_ptr(), M, N, M_pad, N_pad, K_pad, stream);
        }
    } else {
        if (M <= 64) {
            launch_pre_vec32_config<64, 64, 32, 32, 128, 3, false>(
                a_ptr, b_ptr, sa_ptr, sb_ptr, c.data_ptr(), M, N, M_pad, N_pad, K_pad, stream);
        } else {
            launch_pre_vec32_config<128, 128, 32, 64, 256, 1, false>(
                a_ptr, b_ptr, sa_ptr, sb_ptr, c.data_ptr(), M, N, M_pad, N_pad, K_pad, stream);
        }
    }
    return c;
}

template <int BM, int BN, int WM, int WN, int THREADS, bool TRANSPOSE_B, bool OUT_FP32>
void launch_vec32_config(
    const uint16_t* A, const uint16_t* B, void* C,
    int M, int N, int K, bool aligned_a, bool aligned_b, cudaStream_t stream) {
    constexpr int NUM_WARPS = THREADS / 32;
    constexpr size_t smem_bytes =
        sizeof(half) * (2 * BM * BK + 2 * BN * BK) +
        sizeof(float) * (2 * BM + 2 * BN + BN) +
        sizeof(uint16_t) * (NUM_WARPS * BN);
    auto kernel = sm75_bf16_tc_vec32_kernel<BM, BN, WM, WN, THREADS, TRANSPOSE_B, OUT_FP32>;
    if constexpr (smem_bytes > 49152) {
        TORCH_CHECK(
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)) == cudaSuccess,
            "cudaFuncSetAttribute failed for vec32 dynamic shared memory");
    }
    int grid_m = (M + BM - 1) / BM;
    int grid_n = (N + BN - 1) / BN;
    int64_t grid_ctas = static_cast<int64_t>(grid_m) * grid_n;
    TORCH_CHECK(grid_ctas <= 2147483647LL, "vec32 CTA grid exceeds CUDA maxGridSize.x");
    kernel<<<static_cast<unsigned int>(grid_ctas), THREADS, smem_bytes, stream>>>(
        A, B, C, M, N, K, grid_m, grid_n, aligned_a, aligned_b);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int BM, int BN, int WM, int WN, int THREADS, bool TRANSPOSE_B, bool OUT_FP32>
void launch_tile_config(
    const uint16_t* A, const uint16_t* B, void* C,
    int M, int N, int K, bool aligned_a, bool aligned_b, cudaStream_t stream) {
    constexpr int NUM_WARPS = THREADS / 32;
    constexpr size_t smem_bytes =
        sizeof(half) * (2 * BM * BK + 2 * BN * BK) +
        sizeof(int) * 4 +
        sizeof(uint32_t) * NUM_WARPS;
    auto kernel = sm75_bf16_tc_tile_kernel<BM, BN, WM, WN, THREADS, TRANSPOSE_B, OUT_FP32>;
    if constexpr (smem_bytes > 49152) {
        TORCH_CHECK(
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)) == cudaSuccess,
            "cudaFuncSetAttribute failed for tile dynamic shared memory");
    }
    int grid_m = (M + BM - 1) / BM;
    int grid_n = (N + BN - 1) / BN;
    int64_t grid_ctas = static_cast<int64_t>(grid_m) * grid_n;
    TORCH_CHECK(grid_ctas <= 2147483647LL, "tile CTA grid exceeds CUDA maxGridSize.x");
    kernel<<<static_cast<unsigned int>(grid_ctas), THREADS, smem_bytes, stream>>>(
        A, B, C, M, N, K, grid_m, grid_n, aligned_a, aligned_b);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool TRANSPOSE_B, bool OUT_FP32>
void dispatch_fused_kernel(
    const uint16_t* A, const uint16_t* B, void* C,
    int M, int N, int K, bool is_vec32,
    bool aligned_a, bool aligned_b, cudaStream_t stream) {
    if (is_vec32) {
        if (M <= 64) {
            launch_vec32_config<64, 64, 32, 32, 128, TRANSPOSE_B, OUT_FP32>(
                A, B, C, M, N, K, aligned_a, aligned_b, stream);
        } else if (static_cast<int64_t>(M) * N < 1024LL * 1024LL) {
            launch_vec32_config<128, 64, 64, 32, 128, TRANSPOSE_B, OUT_FP32>(
                A, B, C, M, N, K, aligned_a, aligned_b, stream);
        } else {
            launch_vec32_config<128, 128, 32, 64, 256, TRANSPOSE_B, OUT_FP32>(
                A, B, C, M, N, K, aligned_a, aligned_b, stream);
        }
    } else {
        if (M <= 64) {
            launch_tile_config<64, 64, 32, 32, 128, TRANSPOSE_B, OUT_FP32>(
                A, B, C, M, N, K, aligned_a, aligned_b, stream);
        } else if (static_cast<int64_t>(M) * N < 1024LL * 1024LL) {
            launch_tile_config<128, 64, 64, 32, 128, TRANSPOSE_B, OUT_FP32>(
                A, B, C, M, N, K, aligned_a, aligned_b, stream);
        } else {
            launch_tile_config<128, 128, 32, 64, 256, TRANSPOSE_B, OUT_FP32>(
                A, B, C, M, N, K, aligned_a, aligned_b, stream);
        }
    }
}

// ============================================================================
// Shared-Scale Tensor Core LoRA Device Kernels & Helpers (SM 7.5 HMMA / cuBLAS)
// ============================================================================

enum class LoRADtype : int {
    BF16 = 0,
    FP16 = 1,
    FP32 = 2,
};

LoRADtype parse_lora_dtype(at::ScalarType st) {
    if (st == at::kBFloat16) return LoRADtype::BF16;
    if (st == at::kHalf) return LoRADtype::FP16;
    if (st == at::kFloat) return LoRADtype::FP32;
    TORCH_CHECK(false, "LoRA tensor dtype must be bfloat16, float16, or float32");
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

__device__ __forceinline__ float load_lora_elem(const void* ptr, size_t idx, LoRADtype dt) {
    if (dt == LoRADtype::BF16) {
        return bf16_bits_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
    }
    if (dt == LoRADtype::FP16) {
        return __half2float(static_cast<const half*>(ptr)[idx]);
    }
    return static_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ void store_lora_elem(void* ptr, size_t idx, float v, LoRADtype dt) {
    if (dt == LoRADtype::BF16) {
        static_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16_rn(v);
    } else if (dt == LoRADtype::FP16) {
        static_cast<half*>(ptr)[idx] = __float2half_rn(v);
    } else {
        static_cast<float*>(ptr)[idx] = v;
    }
}

__global__ __launch_bounds__(256) void quantize_lora_rowscale_padded_kernel(
    const void* __restrict__ in_ptr,
    LoRADtype dt,
    half* __restrict__ out_fp16,
    float* __restrict__ row_scales,
    int rows, int cols, int rows_pad, int cols_pad) {

    __shared__ float warp_max[8];
    __shared__ float s_inv;

    const int row = blockIdx.x;
    if (row >= rows_pad) return;
    const int tid = threadIdx.x;
    half* r_out = out_fp16 + static_cast<size_t>(row) * cols_pad;

    if (row >= rows) {
        for (int c = tid; c < cols_pad; c += 256) {
            r_out[c] = __float2half(0.0f);
        }
        if (tid == 0) row_scales[row] = 0.0f;
        return;
    }

    const size_t row_off = static_cast<size_t>(row) * cols;
    float m_abs = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        m_abs = fmaxf(m_abs, fabsf(load_lora_elem(in_ptr, row_off + c, dt)));
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        m_abs = fmaxf(m_abs, __shfl_xor_sync(0xffffffffu, m_abs, mask));
    }
    if ((tid & 31) == 0) warp_max[tid >> 5] = m_abs;
    __syncthreads();
    if (tid == 0) {
        float gm = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gm = fmaxf(gm, warp_max[w]);
        int shift = compute_f32_shift(gm);
        row_scales[row] = (gm == 0.0f) ? 0.0f : exp2_clamped(shift);
        s_inv = exp2_clamped(-shift);
    }
    __syncthreads();
    const float inv_s = s_inv;
    for (int c = tid; c < cols_pad; c += 256) {
        float v = (c < cols) ? (load_lora_elem(in_ptr, row_off + c, dt) * inv_s) : 0.0f;
        r_out[c] = __float2half_rn(v);
    }
}

__global__ __launch_bounds__(64) void finalize_and_pack_u_rowscale_kernel(
    const float* __restrict__ in_raw_f32,
    const float* __restrict__ row_s,
    const float* __restrict__ col_s,
    float extra_scalar,
    float* __restrict__ save_u_f32,
    half* __restrict__ out_fp16,
    float* __restrict__ out_scales,
    int M, int r, int r_pad) {

    __shared__ float warp_max[2];
    __shared__ float s_inv;

    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float rs = __ldg(row_s + m) * extra_scalar;
    const float* r_in = in_raw_f32 + static_cast<size_t>(m) * r_pad;
    half* r_out = out_fp16 + static_cast<size_t>(m) * r_pad;

    float m_abs = 0.0f;
    for (int j = tid; j < r_pad; j += 64) {
        float val = (j < r) ? (r_in[j] * (rs * __ldg(col_s + j))) : 0.0f;
        if (save_u_f32 != nullptr && j < r) {
            save_u_f32[static_cast<size_t>(m) * r + j] = val;
        }
        m_abs = fmaxf(m_abs, fabsf(val));
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        m_abs = fmaxf(m_abs, __shfl_xor_sync(0xffffffffu, m_abs, mask));
    }
    if ((tid & 31) == 0) warp_max[tid >> 5] = m_abs;
    __syncthreads();
    if (tid == 0) {
        float gm = fmaxf(warp_max[0], warp_max[1]);
        int shift = compute_f32_shift(gm);
        out_scales[m] = (gm == 0.0f) ? 0.0f : exp2_clamped(shift);
        s_inv = exp2_clamped(-shift);
    }
    __syncthreads();
    const float inv_s = s_inv;
    for (int j = tid; j < r_pad; j += 64) {
        float val = (j < r) ? (r_in[j] * (rs * __ldg(col_s + j))) : 0.0f;
        r_out[j] = __float2half_rn(val * inv_s);
    }
}

__global__ __launch_bounds__(256) void pack_mr_colscale_kernel(
    const float* __restrict__ in_f32,
    int in_stride,
    const float* __restrict__ row_m1,
    const float* __restrict__ row_m2,
    const float* __restrict__ col_m,
    float scalar_scale,
    half* __restrict__ out_fp16,
    float* __restrict__ out_col_scales,
    int M, int r, int r_pad) {

    __shared__ float warp_max[8];
    __shared__ float s_inv;

    const int j = blockIdx.x;
    if (j >= r_pad) return;
    const int tid = threadIdx.x;

    if (j >= r) {
        for (int m = tid; m < M; m += 256) {
            out_fp16[static_cast<size_t>(m) * r_pad + j] = __float2half(0.0f);
        }
        if (tid == 0) out_col_scales[j] = 0.0f;
        return;
    }

    const float c_mul = scalar_scale * (col_m != nullptr ? __ldg(col_m + j) : 1.0f);
    float m_abs = 0.0f;
    for (int m = tid; m < M; m += 256) {
        float rm = __ldg(row_m1 + m) * (row_m2 != nullptr ? __ldg(row_m2 + m) : 1.0f);
        float v = in_f32[static_cast<size_t>(m) * in_stride + j] * (c_mul * rm);
        m_abs = fmaxf(m_abs, fabsf(v));
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        m_abs = fmaxf(m_abs, __shfl_xor_sync(0xffffffffu, m_abs, mask));
    }
    if ((tid & 31) == 0) warp_max[tid >> 5] = m_abs;
    __syncthreads();
    if (tid == 0) {
        float gm = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gm = fmaxf(gm, warp_max[w]);
        int shift = compute_f32_shift(gm);
        out_col_scales[j] = (gm == 0.0f) ? 0.0f : exp2_clamped(shift);
        s_inv = exp2_clamped(-shift);
    }
    __syncthreads();
    const float inv_s = s_inv;
    for (int m = tid; m < M; m += 256) {
        float rm = __ldg(row_m1 + m) * (row_m2 != nullptr ? __ldg(row_m2 + m) : 1.0f);
        float v = in_f32[static_cast<size_t>(m) * in_stride + j] * (c_mul * rm);
        out_fp16[static_cast<size_t>(m) * r_pad + j] = __float2half_rn(v * inv_s);
    }
}

__global__ __launch_bounds__(256) void pack_lora_b_colscale_kernel(
    const void* __restrict__ b_ptr,
    LoRADtype dt,
    half* __restrict__ out_fp16,
    float* __restrict__ out_col_scales,
    int N, int r, int r_pad) {

    __shared__ float warp_max[8];
    __shared__ float s_inv;

    const int j = blockIdx.x;
    if (j >= r_pad) return;
    const int tid = threadIdx.x;

    if (j >= r) {
        for (int n = tid; n < N; n += 256) {
            out_fp16[static_cast<size_t>(n) * r_pad + j] = __float2half(0.0f);
        }
        if (tid == 0) out_col_scales[j] = 0.0f;
        return;
    }

    float m_abs = 0.0f;
    for (int n = tid; n < N; n += 256) {
        float v = load_lora_elem(b_ptr, static_cast<size_t>(n) * r + j, dt);
        m_abs = fmaxf(m_abs, fabsf(v));
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        m_abs = fmaxf(m_abs, __shfl_xor_sync(0xffffffffu, m_abs, mask));
    }
    if ((tid & 31) == 0) warp_max[tid >> 5] = m_abs;
    __syncthreads();
    if (tid == 0) {
        float gm = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gm = fmaxf(gm, warp_max[w]);
        int shift = compute_f32_shift(gm);
        out_col_scales[j] = (gm == 0.0f) ? 0.0f : exp2_clamped(shift);
        s_inv = exp2_clamped(-shift);
    }
    __syncthreads();
    const float inv_s = s_inv;
    for (int n = tid; n < N; n += 256) {
        float v = load_lora_elem(b_ptr, static_cast<size_t>(n) * r + j, dt);
        out_fp16[static_cast<size_t>(n) * r_pad + j] = __float2half_rn(v * inv_s);
    }
}

__global__ __launch_bounds__(256) void pack_lora_a_colscale_kernel(
    const void* __restrict__ a_ptr,
    LoRADtype dt,
    half* __restrict__ out_fp16,
    float* __restrict__ out_col_scales,
    int r, int r_pad, int K) {

    const int k = blockIdx.x * 256 + threadIdx.x;
    if (k >= K) return;

    float m_abs = 0.0f;
    for (int j = 0; j < r; ++j) {
        float v = load_lora_elem(a_ptr, static_cast<size_t>(j) * K + k, dt);
        m_abs = fmaxf(m_abs, fabsf(v));
    }
    int shift = compute_f32_shift(m_abs);
    out_col_scales[k] = (m_abs == 0.0f) ? 0.0f : exp2_clamped(shift);
    const float inv_s = exp2_clamped(-shift);

    for (int j = 0; j < r; ++j) {
        float v = load_lora_elem(a_ptr, static_cast<size_t>(j) * K + k, dt);
        out_fp16[static_cast<size_t>(j) * K + k] = __float2half_rn(v * inv_s);
    }
    for (int j = r; j < r_pad; ++j) {
        out_fp16[static_cast<size_t>(j) * K + k] = __float2half(0.0f);
    }
}

__global__ __launch_bounds__(256) void fused_base_lora_epilogue_kernel(
    const float* __restrict__ c_base_f32,
    const uint16_t* __restrict__ y_base_bf16,
    const float* __restrict__ s_a1,
    const float* __restrict__ s_b1,
    const float* __restrict__ c_lora_f32,
    const float* __restrict__ s_a2,
    const float* __restrict__ s_b2,
    float lora_scaling,
    const void* __restrict__ bias_ptr,
    LoRADtype bias_dt,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N) {

    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * N;
    if (idx >= total) return;

    const int m = static_cast<int>(idx / N);
    const int n = static_cast<int>(idx % N);

    float v = rescale_pow2_pair(c_lora_f32[idx], __ldg(s_a2 + m), __ldg(s_b2 + n)) * lora_scaling;
    if (c_base_f32 != nullptr) {
        v += rescale_pow2_pair(c_base_f32[idx], __ldg(s_a1 + m), __ldg(s_b1 + n));
    } else if (y_base_bf16 != nullptr) {
        v += bf16_bits_to_f32(y_base_bf16[idx]);
    }
    if (bias_ptr != nullptr) {
        v += load_lora_elem(bias_ptr, static_cast<size_t>(n), bias_dt);
    }
    out_bf16[idx] = __float2bfloat16_rn(v);
}

__global__ __launch_bounds__(256) void rescale_lora_grad_cast_kernel(
    const float* __restrict__ raw_f32,
    int raw_stride,
    const float* __restrict__ scales,
    bool is_col_scale,
    void* __restrict__ out_grad,
    LoRADtype out_dt,
    int rows, int cols) {

    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * cols;
    if (idx >= total) return;

    const int r = static_cast<int>(idx / cols);
    const int c = static_cast<int>(idx % cols);
    const float s = __ldg(scales + (is_col_scale ? c : r));
    const float v = raw_f32[static_cast<size_t>(r) * raw_stride + c] * s;
    store_lora_elem(out_grad, idx, v, out_dt);
}

std::tuple<torch::Tensor, torch::Tensor> quantize_lora_rowscale_padded(
    const torch::Tensor& mat, int rows_pad, int cols_pad, cudaStream_t stream) {
    const int rows = static_cast<int>(mat.size(0));
    const int cols = static_cast<int>(mat.size(1));
    LoRADtype dt = parse_lora_dtype(mat.scalar_type());
    auto fp16_t = torch::empty(
        {static_cast<int64_t>(rows_pad), static_cast<int64_t>(cols_pad)}, mat.options().dtype(at::kHalf));
    auto scales_t = torch::empty({static_cast<int64_t>(rows_pad)}, mat.options().dtype(at::kFloat));
    quantize_lora_rowscale_padded_kernel<<<static_cast<unsigned int>(rows_pad), 256, 0, stream>>>(
        mat.data_ptr(), dt,
        reinterpret_cast<half*>(fp16_t.data_ptr<at::Half>()),
        scales_t.data_ptr<float>(),
        rows, cols, rows_pad, cols_pad);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {fp16_t, scales_t};
}

// ============================================================================
// Pass #2B: Fused Prologue/Activation 2^E Row-Pack & Prepacked-X Linear Kernels
// ============================================================================

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<uint16_t*>(&b);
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

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float round_f32_via_bf16(float v) {
    return bf16_bits_to_f32(f32_to_bf16_bits(v));
}

__global__ __launch_bounds__(256) void fused_rmsnorm_pack_bf16_vec8_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    half* __restrict__ out_fp16,
    float* __restrict__ row_scales,
    int64_t rows,
    int64_t cols,
    float eps) {

    __shared__ float warp_sum[8];
    __shared__ uint16_t warp_max[8];
    __shared__ float s_rstd;
    __shared__ float s_inv;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;

    const uint16_t* rx = x + row * cols;
    half* r_out = out_fp16 + row * cols;

    float sum_sq = 0.0f;
    if (cols <= 8192) {
        Bf16Vec8 x_regs[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int64_t c = static_cast<int64_t>(p * 256 + tid) * 8;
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
            s_rstd = rsqrtf(total / static_cast<float>(cols) + eps);
        }
        __syncthreads();
        const float rstd = s_rstd;

        uint16_t m = 0u;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int64_t c = static_cast<int64_t>(p * 256 + tid) * 8;
            if (c < cols) {
                uint4 w_raw = __ldg(reinterpret_cast<const uint4*>(weight + c));
                Bf16Vec8 wv;
                *reinterpret_cast<uint4*>(&wv) = w_raw;
                Bf16Vec8 hv = pack_f32x8_to_bf16(
                    bf16_bits_to_f32(x_regs[p].u[0]) * rstd * bf16_bits_to_f32(wv.u[0]),
                    bf16_bits_to_f32(x_regs[p].u[1]) * rstd * bf16_bits_to_f32(wv.u[1]),
                    bf16_bits_to_f32(x_regs[p].u[2]) * rstd * bf16_bits_to_f32(wv.u[2]),
                    bf16_bits_to_f32(x_regs[p].u[3]) * rstd * bf16_bits_to_f32(wv.u[3]),
                    bf16_bits_to_f32(x_regs[p].u[4]) * rstd * bf16_bits_to_f32(wv.u[4]),
                    bf16_bits_to_f32(x_regs[p].u[5]) * rstd * bf16_bits_to_f32(wv.u[5]),
                    bf16_bits_to_f32(x_regs[p].u[6]) * rstd * bf16_bits_to_f32(wv.u[6]),
                    bf16_bits_to_f32(x_regs[p].u[7]) * rstd * bf16_bits_to_f32(wv.u[7]));
                x_regs[p] = hv;
                m = max(m, vec8_max_abs(hv));
            }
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
            row_scales[row] = (gm == 0u) ? 0.0f : exp2_clamped(shift);
            s_inv = exp2_clamped(-shift);
        }
        __syncthreads();
        const float inv_s = s_inv;

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int64_t c = static_cast<int64_t>(p * 256 + tid) * 8;
            if (c < cols) {
                *reinterpret_cast<uint4*>(r_out + c) = convert_vec8_scaled(x_regs[p], inv_s);
            }
        }
    } else {
        for (int64_t c = static_cast<int64_t>(tid) * 8; c < cols; c += 256 * 8) {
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
            s_rstd = rsqrtf(total / static_cast<float>(cols) + eps);
        }
        __syncthreads();
        const float rstd = s_rstd;

        uint16_t m = 0u;
        for (int64_t c = static_cast<int64_t>(tid) * 8; c < cols; c += 256 * 8) {
            Bf16Vec8 xv = *reinterpret_cast<const Bf16Vec8*>(rx + c);
            Bf16Vec8 wv = *reinterpret_cast<const Bf16Vec8*>(weight + c);
            Bf16Vec8 hv = pack_f32x8_to_bf16(
                bf16_bits_to_f32(xv.u[0]) * rstd * bf16_bits_to_f32(wv.u[0]),
                bf16_bits_to_f32(xv.u[1]) * rstd * bf16_bits_to_f32(wv.u[1]),
                bf16_bits_to_f32(xv.u[2]) * rstd * bf16_bits_to_f32(wv.u[2]),
                bf16_bits_to_f32(xv.u[3]) * rstd * bf16_bits_to_f32(wv.u[3]),
                bf16_bits_to_f32(xv.u[4]) * rstd * bf16_bits_to_f32(wv.u[4]),
                bf16_bits_to_f32(xv.u[5]) * rstd * bf16_bits_to_f32(wv.u[5]),
                bf16_bits_to_f32(xv.u[6]) * rstd * bf16_bits_to_f32(wv.u[6]),
                bf16_bits_to_f32(xv.u[7]) * rstd * bf16_bits_to_f32(wv.u[7]));
            m = max(m, vec8_max_abs(hv));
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
            row_scales[row] = (gm == 0u) ? 0.0f : exp2_clamped(shift);
            s_inv = exp2_clamped(-shift);
        }
        __syncthreads();
        const float inv_s = s_inv;

        for (int64_t c = static_cast<int64_t>(tid) * 8; c < cols; c += 256 * 8) {
            Bf16Vec8 xv = *reinterpret_cast<const Bf16Vec8*>(rx + c);
            Bf16Vec8 wv = *reinterpret_cast<const Bf16Vec8*>(weight + c);
            Bf16Vec8 hv = pack_f32x8_to_bf16(
                bf16_bits_to_f32(xv.u[0]) * rstd * bf16_bits_to_f32(wv.u[0]),
                bf16_bits_to_f32(xv.u[1]) * rstd * bf16_bits_to_f32(wv.u[1]),
                bf16_bits_to_f32(xv.u[2]) * rstd * bf16_bits_to_f32(wv.u[2]),
                bf16_bits_to_f32(xv.u[3]) * rstd * bf16_bits_to_f32(wv.u[3]),
                bf16_bits_to_f32(xv.u[4]) * rstd * bf16_bits_to_f32(wv.u[4]),
                bf16_bits_to_f32(xv.u[5]) * rstd * bf16_bits_to_f32(wv.u[5]),
                bf16_bits_to_f32(xv.u[6]) * rstd * bf16_bits_to_f32(wv.u[6]),
                bf16_bits_to_f32(xv.u[7]) * rstd * bf16_bits_to_f32(wv.u[7]));
            *reinterpret_cast<uint4*>(r_out + c) = convert_vec8_scaled(hv, inv_s);
        }
    }
}

__global__ __launch_bounds__(256) void fused_rmsnorm_pack_bf16_scalar_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    half* __restrict__ out_fp16,
    float* __restrict__ row_scales,
    int64_t rows,
    int64_t cols,
    float eps) {

    __shared__ float warp_sum[8];
    __shared__ uint16_t warp_max[8];
    __shared__ float s_rstd;
    __shared__ float s_inv;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const uint16_t* rx = x + row * cols;
    half* r_out = out_fp16 + row * cols;

    float sum_sq = 0.0f;
    for (int64_t c = tid; c < cols; c += 256) {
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
        s_rstd = rsqrtf(total / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float rstd = s_rstd;

    uint16_t m = 0u;
    for (int64_t c = tid; c < cols; c += 256) {
        uint16_t h = f32_to_bf16_bits(bf16_bits_to_f32(rx[c]) * rstd * bf16_bits_to_f32(weight[c]));
        m = max(m, static_cast<uint16_t>(h & 0x7FFFu));
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, mask));
    if ((tid & 31) == 0) warp_max[tid >> 5] = m;
    __syncthreads();
    if (tid == 0) {
        uint16_t gm = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gm = max(gm, warp_max[w]);
        int shift = compute_vec_shift(gm);
        row_scales[row] = (gm == 0u) ? 0.0f : exp2_clamped(shift);
        s_inv = exp2_clamped(-shift);
    }
    __syncthreads();
    const float inv_s = s_inv;

    for (int64_t c = tid; c < cols; c += 256) {
        uint16_t h = f32_to_bf16_bits(bf16_bits_to_f32(rx[c]) * rstd * bf16_bits_to_f32(weight[c]));
        r_out[c] = __float2half_rn(bf16_bits_to_f32(h) * inv_s);
    }
}

__global__ __launch_bounds__(256) void fused_residual_rmsnorm_pack_bf16_vec8_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ res_out,
    half* __restrict__ out_fp16,
    float* __restrict__ row_scales,
    int64_t rows,
    int64_t cols,
    float eps) {

    __shared__ float warp_sum[8];
    __shared__ uint16_t warp_max[8];
    __shared__ float s_rstd;
    __shared__ float s_inv;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;

    const uint16_t* rx = x + row * cols;
    const uint16_t* rd = delta + row * cols;
    uint16_t* rres = res_out + row * cols;
    half* r_out = out_fp16 + row * cols;

    float sum_sq = 0.0f;
    if (cols <= 8192) {
        Bf16Vec8 res_regs[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int64_t c = static_cast<int64_t>(p * 256 + tid) * 8;
            if (c < cols) {
                Bf16Vec8 xv = *reinterpret_cast<const Bf16Vec8*>(rx + c);
                Bf16Vec8 dv = *reinterpret_cast<const Bf16Vec8*>(rd + c);
                Bf16Vec8 rv = pack_f32x8_to_bf16(
                    bf16_bits_to_f32(xv.u[0]) + bf16_bits_to_f32(dv.u[0]),
                    bf16_bits_to_f32(xv.u[1]) + bf16_bits_to_f32(dv.u[1]),
                    bf16_bits_to_f32(xv.u[2]) + bf16_bits_to_f32(dv.u[2]),
                    bf16_bits_to_f32(xv.u[3]) + bf16_bits_to_f32(dv.u[3]),
                    bf16_bits_to_f32(xv.u[4]) + bf16_bits_to_f32(dv.u[4]),
                    bf16_bits_to_f32(xv.u[5]) + bf16_bits_to_f32(dv.u[5]),
                    bf16_bits_to_f32(xv.u[6]) + bf16_bits_to_f32(dv.u[6]),
                    bf16_bits_to_f32(xv.u[7]) + bf16_bits_to_f32(dv.u[7]));
                *reinterpret_cast<Bf16Vec8*>(rres + c) = rv;
                res_regs[p] = rv;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float v = bf16_bits_to_f32(rv.u[i]);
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
            s_rstd = rsqrtf(total / static_cast<float>(cols) + eps);
        }
        __syncthreads();
        const float rstd = s_rstd;

        uint16_t m = 0u;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int64_t c = static_cast<int64_t>(p * 256 + tid) * 8;
            if (c < cols) {
                uint4 w_raw = __ldg(reinterpret_cast<const uint4*>(weight + c));
                Bf16Vec8 wv;
                *reinterpret_cast<uint4*>(&wv) = w_raw;
                Bf16Vec8 hv = pack_f32x8_to_bf16(
                    bf16_bits_to_f32(res_regs[p].u[0]) * rstd * bf16_bits_to_f32(wv.u[0]),
                    bf16_bits_to_f32(res_regs[p].u[1]) * rstd * bf16_bits_to_f32(wv.u[1]),
                    bf16_bits_to_f32(res_regs[p].u[2]) * rstd * bf16_bits_to_f32(wv.u[2]),
                    bf16_bits_to_f32(res_regs[p].u[3]) * rstd * bf16_bits_to_f32(wv.u[3]),
                    bf16_bits_to_f32(res_regs[p].u[4]) * rstd * bf16_bits_to_f32(wv.u[4]),
                    bf16_bits_to_f32(res_regs[p].u[5]) * rstd * bf16_bits_to_f32(wv.u[5]),
                    bf16_bits_to_f32(res_regs[p].u[6]) * rstd * bf16_bits_to_f32(wv.u[6]),
                    bf16_bits_to_f32(res_regs[p].u[7]) * rstd * bf16_bits_to_f32(wv.u[7]));
                res_regs[p] = hv;
                m = max(m, vec8_max_abs(hv));
            }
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
            row_scales[row] = (gm == 0u) ? 0.0f : exp2_clamped(shift);
            s_inv = exp2_clamped(-shift);
        }
        __syncthreads();
        const float inv_s = s_inv;

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int64_t c = static_cast<int64_t>(p * 256 + tid) * 8;
            if (c < cols) {
                *reinterpret_cast<uint4*>(r_out + c) = convert_vec8_scaled(res_regs[p], inv_s);
            }
        }
    } else {
        for (int64_t c = static_cast<int64_t>(tid) * 8; c < cols; c += 256 * 8) {
            Bf16Vec8 xv = *reinterpret_cast<const Bf16Vec8*>(rx + c);
            Bf16Vec8 dv = *reinterpret_cast<const Bf16Vec8*>(rd + c);
            Bf16Vec8 rv = pack_f32x8_to_bf16(
                bf16_bits_to_f32(xv.u[0]) + bf16_bits_to_f32(dv.u[0]),
                bf16_bits_to_f32(xv.u[1]) + bf16_bits_to_f32(dv.u[1]),
                bf16_bits_to_f32(xv.u[2]) + bf16_bits_to_f32(dv.u[2]),
                bf16_bits_to_f32(xv.u[3]) + bf16_bits_to_f32(dv.u[3]),
                bf16_bits_to_f32(xv.u[4]) + bf16_bits_to_f32(dv.u[4]),
                bf16_bits_to_f32(xv.u[5]) + bf16_bits_to_f32(dv.u[5]),
                bf16_bits_to_f32(xv.u[6]) + bf16_bits_to_f32(dv.u[6]),
                bf16_bits_to_f32(xv.u[7]) + bf16_bits_to_f32(dv.u[7]));
            *reinterpret_cast<Bf16Vec8*>(rres + c) = rv;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = bf16_bits_to_f32(rv.u[i]);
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
            s_rstd = rsqrtf(total / static_cast<float>(cols) + eps);
        }
        __syncthreads();
        const float rstd = s_rstd;

        uint16_t m = 0u;
        for (int64_t c = static_cast<int64_t>(tid) * 8; c < cols; c += 256 * 8) {
            Bf16Vec8 rv = *reinterpret_cast<const Bf16Vec8*>(rres + c);
            Bf16Vec8 wv = *reinterpret_cast<const Bf16Vec8*>(weight + c);
            Bf16Vec8 hv = pack_f32x8_to_bf16(
                bf16_bits_to_f32(rv.u[0]) * rstd * bf16_bits_to_f32(wv.u[0]),
                bf16_bits_to_f32(rv.u[1]) * rstd * bf16_bits_to_f32(wv.u[1]),
                bf16_bits_to_f32(rv.u[2]) * rstd * bf16_bits_to_f32(wv.u[2]),
                bf16_bits_to_f32(rv.u[3]) * rstd * bf16_bits_to_f32(wv.u[3]),
                bf16_bits_to_f32(rv.u[4]) * rstd * bf16_bits_to_f32(wv.u[4]),
                bf16_bits_to_f32(rv.u[5]) * rstd * bf16_bits_to_f32(wv.u[5]),
                bf16_bits_to_f32(rv.u[6]) * rstd * bf16_bits_to_f32(wv.u[6]),
                bf16_bits_to_f32(rv.u[7]) * rstd * bf16_bits_to_f32(wv.u[7]));
            m = max(m, vec8_max_abs(hv));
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
            row_scales[row] = (gm == 0u) ? 0.0f : exp2_clamped(shift);
            s_inv = exp2_clamped(-shift);
        }
        __syncthreads();
        const float inv_s = s_inv;

        for (int64_t c = static_cast<int64_t>(tid) * 8; c < cols; c += 256 * 8) {
            Bf16Vec8 rv = *reinterpret_cast<const Bf16Vec8*>(rres + c);
            Bf16Vec8 wv = *reinterpret_cast<const Bf16Vec8*>(weight + c);
            Bf16Vec8 hv = pack_f32x8_to_bf16(
                bf16_bits_to_f32(rv.u[0]) * rstd * bf16_bits_to_f32(wv.u[0]),
                bf16_bits_to_f32(rv.u[1]) * rstd * bf16_bits_to_f32(wv.u[1]),
                bf16_bits_to_f32(rv.u[2]) * rstd * bf16_bits_to_f32(wv.u[2]),
                bf16_bits_to_f32(rv.u[3]) * rstd * bf16_bits_to_f32(wv.u[3]),
                bf16_bits_to_f32(rv.u[4]) * rstd * bf16_bits_to_f32(wv.u[4]),
                bf16_bits_to_f32(rv.u[5]) * rstd * bf16_bits_to_f32(wv.u[5]),
                bf16_bits_to_f32(rv.u[6]) * rstd * bf16_bits_to_f32(wv.u[6]),
                bf16_bits_to_f32(rv.u[7]) * rstd * bf16_bits_to_f32(wv.u[7]));
            *reinterpret_cast<uint4*>(r_out + c) = convert_vec8_scaled(hv, inv_s);
        }
    }
}

__global__ __launch_bounds__(256) void fused_residual_rmsnorm_pack_bf16_scalar_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ res_out,
    half* __restrict__ out_fp16,
    float* __restrict__ row_scales,
    int64_t rows,
    int64_t cols,
    float eps) {

    __shared__ float warp_sum[8];
    __shared__ uint16_t warp_max[8];
    __shared__ float s_rstd;
    __shared__ float s_inv;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const uint16_t* rx = x + row * cols;
    const uint16_t* rd = delta + row * cols;
    uint16_t* rres = res_out + row * cols;
    half* r_out = out_fp16 + row * cols;

    float sum_sq = 0.0f;
    for (int64_t c = tid; c < cols; c += 256) {
        uint16_t r_bits = f32_to_bf16_bits(bf16_bits_to_f32(rx[c]) + bf16_bits_to_f32(rd[c]));
        rres[c] = r_bits;
        float v = bf16_bits_to_f32(r_bits);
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
        s_rstd = rsqrtf(total / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float rstd = s_rstd;

    uint16_t m = 0u;
    for (int64_t c = tid; c < cols; c += 256) {
        uint16_t h = f32_to_bf16_bits(bf16_bits_to_f32(rres[c]) * rstd * bf16_bits_to_f32(weight[c]));
        m = max(m, static_cast<uint16_t>(h & 0x7FFFu));
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, mask));
    if ((tid & 31) == 0) warp_max[tid >> 5] = m;
    __syncthreads();
    if (tid == 0) {
        uint16_t gm = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gm = max(gm, warp_max[w]);
        int shift = compute_vec_shift(gm);
        row_scales[row] = (gm == 0u) ? 0.0f : exp2_clamped(shift);
        s_inv = exp2_clamped(-shift);
    }
    __syncthreads();
    const float inv_s = s_inv;

    for (int64_t c = tid; c < cols; c += 256) {
        uint16_t h = f32_to_bf16_bits(bf16_bits_to_f32(rres[c]) * rstd * bf16_bits_to_f32(weight[c]));
        r_out[c] = __float2half_rn(bf16_bits_to_f32(h) * inv_s);
    }
}

template <int THREADS, int PASSES>
__global__ __launch_bounds__(THREADS) void fused_swiglu_pack_bf16_reg_kernel(
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ up,
    half* __restrict__ out_fp16,
    float* __restrict__ row_scales,
    int64_t rows,
    int64_t cols) {

    constexpr int NUM_WARPS = THREADS / 32;
    __shared__ uint16_t warp_max[NUM_WARPS];
    __shared__ float s_inv;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;

    const uint16_t* rg = gate + row * cols;
    const uint16_t* ru = up + row * cols;
    half* r_out = out_fp16 + row * cols;

    Bf16Vec8 act_regs[PASSES];
    uint16_t m = 0u;
    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int64_t c = static_cast<int64_t>(p * THREADS + tid) * 8;
        if (c < cols) {
            Bf16Vec8 gv = *reinterpret_cast<const Bf16Vec8*>(rg + c);
            Bf16Vec8 uv = *reinterpret_cast<const Bf16Vec8*>(ru + c);
            Bf16Vec8 yv = pack_f32x8_to_bf16(
                silu_f32(bf16_bits_to_f32(gv.u[0])) * bf16_bits_to_f32(uv.u[0]),
                silu_f32(bf16_bits_to_f32(gv.u[1])) * bf16_bits_to_f32(uv.u[1]),
                silu_f32(bf16_bits_to_f32(gv.u[2])) * bf16_bits_to_f32(uv.u[2]),
                silu_f32(bf16_bits_to_f32(gv.u[3])) * bf16_bits_to_f32(uv.u[3]),
                silu_f32(bf16_bits_to_f32(gv.u[4])) * bf16_bits_to_f32(uv.u[4]),
                silu_f32(bf16_bits_to_f32(gv.u[5])) * bf16_bits_to_f32(uv.u[5]),
                silu_f32(bf16_bits_to_f32(gv.u[6])) * bf16_bits_to_f32(uv.u[6]),
                silu_f32(bf16_bits_to_f32(gv.u[7])) * bf16_bits_to_f32(uv.u[7]));
            act_regs[p] = yv;
            m = max(m, vec8_max_abs(yv));
        }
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
        for (int w = 0; w < NUM_WARPS; ++w) gm = max(gm, warp_max[w]);
        int shift = compute_vec_shift(gm);
        row_scales[row] = (gm == 0u) ? 0.0f : exp2_clamped(shift);
        s_inv = exp2_clamped(-shift);
    }
    __syncthreads();
    const float inv_s = s_inv;

    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int64_t c = static_cast<int64_t>(p * THREADS + tid) * 8;
        if (c < cols) {
            *reinterpret_cast<uint4*>(r_out + c) = convert_vec8_scaled(act_regs[p], inv_s);
        }
    }
}

__global__ __launch_bounds__(256) void fused_swiglu_pack_bf16_stream_kernel(
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ up,
    half* __restrict__ out_fp16,
    float* __restrict__ row_scales,
    int64_t rows,
    int64_t cols,
    bool aligned8) {

    __shared__ uint16_t warp_max[8];
    __shared__ float s_inv;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const uint16_t* rg = gate + row * cols;
    const uint16_t* ru = up + row * cols;
    half* r_out = out_fp16 + row * cols;

    uint16_t m = 0u;
    if (aligned8) {
        for (int64_t c = static_cast<int64_t>(tid) * 8; c < cols; c += 256 * 8) {
            Bf16Vec8 gv = *reinterpret_cast<const Bf16Vec8*>(rg + c);
            Bf16Vec8 uv = *reinterpret_cast<const Bf16Vec8*>(ru + c);
            Bf16Vec8 yv = pack_f32x8_to_bf16(
                silu_f32(bf16_bits_to_f32(gv.u[0])) * bf16_bits_to_f32(uv.u[0]),
                silu_f32(bf16_bits_to_f32(gv.u[1])) * bf16_bits_to_f32(uv.u[1]),
                silu_f32(bf16_bits_to_f32(gv.u[2])) * bf16_bits_to_f32(uv.u[2]),
                silu_f32(bf16_bits_to_f32(gv.u[3])) * bf16_bits_to_f32(uv.u[3]),
                silu_f32(bf16_bits_to_f32(gv.u[4])) * bf16_bits_to_f32(uv.u[4]),
                silu_f32(bf16_bits_to_f32(gv.u[5])) * bf16_bits_to_f32(uv.u[5]),
                silu_f32(bf16_bits_to_f32(gv.u[6])) * bf16_bits_to_f32(uv.u[6]),
                silu_f32(bf16_bits_to_f32(gv.u[7])) * bf16_bits_to_f32(uv.u[7]));
            m = max(m, vec8_max_abs(yv));
        }
    } else {
        for (int64_t c = tid; c < cols; c += 256) {
            uint16_t y = f32_to_bf16_bits(silu_f32(bf16_bits_to_f32(rg[c])) * bf16_bits_to_f32(ru[c]));
            m = max(m, static_cast<uint16_t>(y & 0x7FFFu));
        }
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, mask));
    if ((tid & 31) == 0) warp_max[tid >> 5] = m;
    __syncthreads();
    if (tid == 0) {
        uint16_t gm = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gm = max(gm, warp_max[w]);
        int shift = compute_vec_shift(gm);
        row_scales[row] = (gm == 0u) ? 0.0f : exp2_clamped(shift);
        s_inv = exp2_clamped(-shift);
    }
    __syncthreads();
    const float inv_s = s_inv;

    if (aligned8) {
        for (int64_t c = static_cast<int64_t>(tid) * 8; c < cols; c += 256 * 8) {
            Bf16Vec8 gv = *reinterpret_cast<const Bf16Vec8*>(rg + c);
            Bf16Vec8 uv = *reinterpret_cast<const Bf16Vec8*>(ru + c);
            Bf16Vec8 yv = pack_f32x8_to_bf16(
                silu_f32(bf16_bits_to_f32(gv.u[0])) * bf16_bits_to_f32(uv.u[0]),
                silu_f32(bf16_bits_to_f32(gv.u[1])) * bf16_bits_to_f32(uv.u[1]),
                silu_f32(bf16_bits_to_f32(gv.u[2])) * bf16_bits_to_f32(uv.u[2]),
                silu_f32(bf16_bits_to_f32(gv.u[3])) * bf16_bits_to_f32(uv.u[3]),
                silu_f32(bf16_bits_to_f32(gv.u[4])) * bf16_bits_to_f32(uv.u[4]),
                silu_f32(bf16_bits_to_f32(gv.u[5])) * bf16_bits_to_f32(uv.u[5]),
                silu_f32(bf16_bits_to_f32(gv.u[6])) * bf16_bits_to_f32(uv.u[6]),
                silu_f32(bf16_bits_to_f32(gv.u[7])) * bf16_bits_to_f32(uv.u[7]));
            *reinterpret_cast<uint4*>(r_out + c) = convert_vec8_scaled(yv, inv_s);
        }
    } else {
        for (int64_t c = tid; c < cols; c += 256) {
            uint16_t y = f32_to_bf16_bits(silu_f32(bf16_bits_to_f32(rg[c])) * bf16_bits_to_f32(ru[c]));
            r_out[c] = __float2half_rn(bf16_bits_to_f32(y) * inv_s);
        }
    }
}

__global__ __launch_bounds__(256) void fused_transpose_bhsd_pack_bf16_kernel(
    const uint16_t* __restrict__ x_bhsd,
    half* __restrict__ out_fp16,
    float* __restrict__ row_scales,
    int64_t stride_b,
    int64_t stride_h,
    int64_t stride_s,
    int64_t S,
    int64_t H,
    int64_t D,
    int64_t rows,
    bool aligned8) {

    __shared__ uint16_t warp_max[8];
    __shared__ float s_inv;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;

    const int64_t b = row / S;
    const int64_t s = row % S;
    const int64_t cols = H * D;
    const uint16_t* base_bs = x_bhsd + b * stride_b + s * stride_s;
    half* r_out = out_fp16 + row * cols;

    uint16_t m = 0u;
    if (aligned8 && cols <= 8192) {
        Bf16Vec8 regs[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int64_t c = static_cast<int64_t>(p * 256 + tid) * 8;
            if (c < cols) {
                const int64_t h = c / D;
                const int64_t d = c % D;
                regs[p] = *reinterpret_cast<const Bf16Vec8*>(base_bs + h * stride_h + d);
                m = max(m, vec8_max_abs(regs[p]));
            }
        }
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, mask));
        if ((tid & 31) == 0) warp_max[tid >> 5] = m;
        __syncthreads();
        if (tid == 0) {
            uint16_t gm = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) gm = max(gm, warp_max[w]);
            int shift = compute_vec_shift(gm);
            row_scales[row] = (gm == 0u) ? 0.0f : exp2_clamped(shift);
            s_inv = exp2_clamped(-shift);
        }
        __syncthreads();
        const float inv_s = s_inv;

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int64_t c = static_cast<int64_t>(p * 256 + tid) * 8;
            if (c < cols) {
                *reinterpret_cast<uint4*>(r_out + c) = convert_vec8_scaled(regs[p], inv_s);
            }
        }
    } else if (aligned8) {
        for (int64_t c = static_cast<int64_t>(tid) * 8; c < cols; c += 256 * 8) {
            const int64_t h = c / D;
            const int64_t d = c % D;
            Bf16Vec8 v = *reinterpret_cast<const Bf16Vec8*>(base_bs + h * stride_h + d);
            m = max(m, vec8_max_abs(v));
        }
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, mask));
        if ((tid & 31) == 0) warp_max[tid >> 5] = m;
        __syncthreads();
        if (tid == 0) {
            uint16_t gm = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) gm = max(gm, warp_max[w]);
            int shift = compute_vec_shift(gm);
            row_scales[row] = (gm == 0u) ? 0.0f : exp2_clamped(shift);
            s_inv = exp2_clamped(-shift);
        }
        __syncthreads();
        const float inv_s = s_inv;
        for (int64_t c = static_cast<int64_t>(tid) * 8; c < cols; c += 256 * 8) {
            const int64_t h = c / D;
            const int64_t d = c % D;
            Bf16Vec8 v = *reinterpret_cast<const Bf16Vec8*>(base_bs + h * stride_h + d);
            *reinterpret_cast<uint4*>(r_out + c) = convert_vec8_scaled(v, inv_s);
        }
    } else {
        for (int64_t c = tid; c < cols; c += 256) {
            const int64_t h = c / D;
            const int64_t d = c % D;
            uint16_t raw = base_bs[h * stride_h + d];
            m = max(m, static_cast<uint16_t>(raw & 0x7FFFu));
        }
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, mask));
        if ((tid & 31) == 0) warp_max[tid >> 5] = m;
        __syncthreads();
        if (tid == 0) {
            uint16_t gm = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) gm = max(gm, warp_max[w]);
            int shift = compute_vec_shift(gm);
            row_scales[row] = (gm == 0u) ? 0.0f : exp2_clamped(shift);
            s_inv = exp2_clamped(-shift);
        }
        __syncthreads();
        const float inv_s = s_inv;
        for (int64_t c = tid; c < cols; c += 256) {
            const int64_t h = c / D;
            const int64_t d = c % D;
            r_out[c] = __float2half_rn(bf16_bits_to_f32(base_bs[h * stride_h + d]) * inv_s);
        }
    }
}

template <bool OUT_FP32>
__global__ __launch_bounds__(256) void rescale_rowcol_bias_res_epilogue_kernel(
    const float* __restrict__ in_f32,
    const float* __restrict__ sA,
    const float* __restrict__ sB,
    const void* __restrict__ bias_ptr,
    LoRADtype bias_dt,
    const void* __restrict__ res_ptr,
    void* __restrict__ out_c,
    int64_t M,
    int64_t N) {

    const size_t n_sz = static_cast<size_t>(N);
    if ((N & 1) == 0) {
        const size_t pair_idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
        const size_t total_pairs = (static_cast<size_t>(M) * n_sz) >> 1;
        if (pair_idx >= total_pairs) return;
        const size_t idx0 = pair_idx << 1;
        const size_t r = idx0 / n_sz;
        const size_t c0 = idx0 % n_sz;
        const float sa = __ldg(sA + r);
        const float2 raw2 = *reinterpret_cast<const float2*>(in_f32 + idx0);
        float v0 = rescale_pow2_pair(raw2.x, sa, __ldg(sB + c0));
        float v1 = rescale_pow2_pair(raw2.y, sa, __ldg(sB + c0 + 1));
        if (bias_ptr != nullptr) {
            v0 += load_lora_elem(bias_ptr, c0, bias_dt);
            v1 += load_lora_elem(bias_ptr, c0 + 1, bias_dt);
        }
        if constexpr (OUT_FP32) {
            if (res_ptr != nullptr) {
                const float* rf = static_cast<const float*>(res_ptr);
                v0 += rf[idx0];
                v1 += rf[idx0 + 1];
            }
            *reinterpret_cast<float2*>(static_cast<float*>(out_c) + idx0) = make_float2(v0, v1);
        } else {
            if (res_ptr == nullptr) {
                *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(out_c) + idx0) =
                    __floats2bfloat162_rn(v0, v1);
            } else {
                const uint16_t* rb = static_cast<const uint16_t*>(res_ptr);
                float o0 = round_f32_via_bf16(v0) + bf16_bits_to_f32(rb[idx0]);
                float o1 = round_f32_via_bf16(v1) + bf16_bits_to_f32(rb[idx0 + 1]);
                *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(out_c) + idx0) =
                    __floats2bfloat162_rn(o0, o1);
            }
        }
    } else {
        const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
        const size_t total = static_cast<size_t>(M) * n_sz;
        if (idx >= total) return;
        const size_t r = idx / n_sz;
        const size_t c = idx % n_sz;
        float v = rescale_pow2_pair(in_f32[idx], __ldg(sA + r), __ldg(sB + c));
        if (bias_ptr != nullptr) {
            v += load_lora_elem(bias_ptr, c, bias_dt);
        }
        if constexpr (OUT_FP32) {
            if (res_ptr != nullptr) v += static_cast<const float*>(res_ptr)[idx];
            static_cast<float*>(out_c)[idx] = v;
        } else {
            if (res_ptr != nullptr) {
                v = round_f32_via_bf16(v) + bf16_bits_to_f32(static_cast<const uint16_t*>(res_ptr)[idx]);
            }
            static_cast<__nv_bfloat16*>(out_c)[idx] = __float2bfloat16_rn(v);
        }
    }
}

__global__ __launch_bounds__(256) void rescale_rowcol_split3_epilogue_kernel(
    const float* __restrict__ in_f32,
    const float* __restrict__ sA,
    const float* __restrict__ sB,
    const void* __restrict__ bias_ptr,
    LoRADtype bias_dt,
    __nv_bfloat16* __restrict__ out0,
    __nv_bfloat16* __restrict__ out1,
    __nv_bfloat16* __restrict__ out2,
    int64_t M,
    int64_t N0,
    int64_t N1,
    int64_t N2) {

    const int64_t N_tot = N0 + N1 + N2;
    const size_t n_sz = static_cast<size_t>(N_tot);
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * n_sz;
    if (idx >= total) return;

    const size_t r = idx / n_sz;
    const size_t c = idx % n_sz;
    float v = rescale_pow2_pair(in_f32[idx], __ldg(sA + r), __ldg(sB + c));
    if (bias_ptr != nullptr) {
        v += load_lora_elem(bias_ptr, c, bias_dt);
    }
    const __nv_bfloat16 out_b = __float2bfloat16_rn(v);
    const int64_t ci = static_cast<int64_t>(c);
    if (ci < N0) {
        out0[r * static_cast<size_t>(N0) + c] = out_b;
    } else if (ci < N0 + N1) {
        out1[r * static_cast<size_t>(N1) + static_cast<size_t>(ci - N0)] = out_b;
    } else {
        out2[r * static_cast<size_t>(N2) + static_cast<size_t>(ci - N0 - N1)] = out_b;
    }
}

template <int THREADS, int PASSES>
__global__ __launch_bounds__(THREADS) void rescale_swiglu_rowscale_pack_reg_kernel(
    const float* __restrict__ in_gu_f32,
    const float* __restrict__ sA,
    const float* __restrict__ sB_gu,
    const void* __restrict__ bias_ptr,
    LoRADtype bias_dt,
    half* __restrict__ out_fp16,
    float* __restrict__ out_scales,
    int64_t rows,
    int64_t mlp) {

    constexpr int NUM_WARPS = THREADS / 32;
    __shared__ uint16_t warp_max[NUM_WARPS];
    __shared__ float s_inv;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;

    const float sa = __ldg(sA + row);
    const float* r_gate = in_gu_f32 + row * (2 * mlp);
    const float* r_up = r_gate + mlp;
    const float* sb_gate = sB_gu;
    const float* sb_up = sB_gu + mlp;
    half* r_out = out_fp16 + row * mlp;

    Bf16Vec8 act_regs[PASSES];
    uint16_t m = 0u;
    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int64_t c = static_cast<int64_t>(p * THREADS + tid) * 8;
        if (c < mlp) {
            const float4 g0 = *reinterpret_cast<const float4*>(r_gate + c);
            const float4 g1 = *reinterpret_cast<const float4*>(r_gate + c + 4);
            const float4 u0 = *reinterpret_cast<const float4*>(r_up + c);
            const float4 u1 = *reinterpret_cast<const float4*>(r_up + c + 4);
            const float4 sg0 = __ldg(reinterpret_cast<const float4*>(sb_gate + c));
            const float4 sg1 = __ldg(reinterpret_cast<const float4*>(sb_gate + c + 4));
            const float4 su0 = __ldg(reinterpret_cast<const float4*>(sb_up + c));
            const float4 su1 = __ldg(reinterpret_cast<const float4*>(sb_up + c + 4));

            float gf[8] = {
                rescale_pow2_pair(g0.x, sa, sg0.x), rescale_pow2_pair(g0.y, sa, sg0.y),
                rescale_pow2_pair(g0.z, sa, sg0.z), rescale_pow2_pair(g0.w, sa, sg0.w),
                rescale_pow2_pair(g1.x, sa, sg1.x), rescale_pow2_pair(g1.y, sa, sg1.y),
                rescale_pow2_pair(g1.z, sa, sg1.z), rescale_pow2_pair(g1.w, sa, sg1.w)
            };
            float uf[8] = {
                rescale_pow2_pair(u0.x, sa, su0.x), rescale_pow2_pair(u0.y, sa, su0.y),
                rescale_pow2_pair(u0.z, sa, su0.z), rescale_pow2_pair(u0.w, sa, su0.w),
                rescale_pow2_pair(u1.x, sa, su1.x), rescale_pow2_pair(u1.y, sa, su1.y),
                rescale_pow2_pair(u1.z, sa, su1.z), rescale_pow2_pair(u1.w, sa, su1.w)
            };
            if (bias_ptr != nullptr) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    gf[i] += load_lora_elem(bias_ptr, static_cast<size_t>(c + i), bias_dt);
                    uf[i] += load_lora_elem(bias_ptr, static_cast<size_t>(mlp + c + i), bias_dt);
                }
            }
            Bf16Vec8 yv = pack_f32x8_to_bf16(
                silu_f32(round_f32_via_bf16(gf[0])) * round_f32_via_bf16(uf[0]),
                silu_f32(round_f32_via_bf16(gf[1])) * round_f32_via_bf16(uf[1]),
                silu_f32(round_f32_via_bf16(gf[2])) * round_f32_via_bf16(uf[2]),
                silu_f32(round_f32_via_bf16(gf[3])) * round_f32_via_bf16(uf[3]),
                silu_f32(round_f32_via_bf16(gf[4])) * round_f32_via_bf16(uf[4]),
                silu_f32(round_f32_via_bf16(gf[5])) * round_f32_via_bf16(uf[5]),
                silu_f32(round_f32_via_bf16(gf[6])) * round_f32_via_bf16(uf[6]),
                silu_f32(round_f32_via_bf16(gf[7])) * round_f32_via_bf16(uf[7]));
            act_regs[p] = yv;
            m = max(m, vec8_max_abs(yv));
        }
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, mask));
    if ((tid & 31) == 0) warp_max[tid >> 5] = m;
    __syncthreads();
    if (tid == 0) {
        uint16_t gm = 0u;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) gm = max(gm, warp_max[w]);
        int shift = compute_vec_shift(gm);
        out_scales[row] = (gm == 0u) ? 0.0f : exp2_clamped(shift);
        s_inv = exp2_clamped(-shift);
    }
    __syncthreads();
    const float inv_s = s_inv;

    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int64_t c = static_cast<int64_t>(p * THREADS + tid) * 8;
        if (c < mlp) {
            *reinterpret_cast<uint4*>(r_out + c) = convert_vec8_scaled(act_regs[p], inv_s);
        }
    }
}

__global__ __launch_bounds__(256) void rescale_swiglu_rowscale_pack_stream_kernel(
    const float* __restrict__ in_gu_f32,
    const float* __restrict__ sA,
    const float* __restrict__ sB_gu,
    const void* __restrict__ bias_ptr,
    LoRADtype bias_dt,
    half* __restrict__ out_fp16,
    float* __restrict__ out_scales,
    int64_t rows,
    int64_t mlp) {

    __shared__ uint16_t warp_max[8];
    __shared__ float s_inv;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;

    const float sa = __ldg(sA + row);
    const float* r_gate = in_gu_f32 + row * (2 * mlp);
    const float* r_up = r_gate + mlp;
    half* r_out = out_fp16 + row * mlp;

    uint16_t m = 0u;
    for (int64_t c = tid; c < mlp; c += 256) {
        float gv = rescale_pow2_pair(r_gate[c], sa, __ldg(sB_gu + c));
        float uv = rescale_pow2_pair(r_up[c], sa, __ldg(sB_gu + mlp + c));
        if (bias_ptr != nullptr) {
            gv += load_lora_elem(bias_ptr, static_cast<size_t>(c), bias_dt);
            uv += load_lora_elem(bias_ptr, static_cast<size_t>(mlp + c), bias_dt);
        }
        uint16_t y = f32_to_bf16_bits(silu_f32(round_f32_via_bf16(gv)) * round_f32_via_bf16(uv));
        m = max(m, static_cast<uint16_t>(y & 0x7FFFu));
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, mask));
    if ((tid & 31) == 0) warp_max[tid >> 5] = m;
    __syncthreads();
    if (tid == 0) {
        uint16_t gm = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gm = max(gm, warp_max[w]);
        int shift = compute_vec_shift(gm);
        out_scales[row] = (gm == 0u) ? 0.0f : exp2_clamped(shift);
        s_inv = exp2_clamped(-shift);
    }
    __syncthreads();
    const float inv_s = s_inv;

    for (int64_t c = tid; c < mlp; c += 256) {
        float gv = rescale_pow2_pair(r_gate[c], sa, __ldg(sB_gu + c));
        float uv = rescale_pow2_pair(r_up[c], sa, __ldg(sB_gu + mlp + c));
        if (bias_ptr != nullptr) {
            gv += load_lora_elem(bias_ptr, static_cast<size_t>(c), bias_dt);
            uv += load_lora_elem(bias_ptr, static_cast<size_t>(mlp + c), bias_dt);
        }
        uint16_t y = f32_to_bf16_bits(silu_f32(round_f32_via_bf16(gv)) * round_f32_via_bf16(uv));
        r_out[c] = __float2half_rn(bf16_bits_to_f32(y) * inv_s);
    }
}

torch::Tensor run_rowcol_cublas_bias_res_from_scaled(
    const torch::Tensor& a_fp16,
    const torch::Tensor& s_a,
    const torch::Tensor& b_fp16,
    const torch::Tensor& s_b,
    const void* bias_ptr,
    LoRADtype bias_dt,
    const void* res_ptr,
    bool transpose_b,
    bool out_fp32,
    cudaStream_t stream) {

    const int64_t M64 = a_fp16.size(0);
    const int64_t K64 = a_fp16.size(1);
    const int64_t N64 = transpose_b ? b_fp16.size(0) : b_fp16.size(1);
    const int M = static_cast<int>(M64);
    const int K = static_cast<int>(K64);
    const int N = static_cast<int>(N64);

    auto c_f32 = torch::empty({M64, N64}, a_fp16.options().dtype(at::kFloat));
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasStatus_t status;
    if (transpose_b) {
        status = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K, &alpha,
            b_fp16.data_ptr<at::Half>(), CUDA_R_16F, K,
            a_fp16.data_ptr<at::Half>(), CUDA_R_16F, K,
            &beta,
            c_f32.data_ptr<float>(), CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        status = cublasGemmEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N,
            N, M, K, &alpha,
            b_fp16.data_ptr<at::Half>(), CUDA_R_16F, N,
            a_fp16.data_ptr<at::Half>(), CUDA_R_16F, K,
            &beta,
            c_f32.data_ptr<float>(), CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cublasGemmEx failed in rowcol_cublas");

    const size_t work = ((N64 & 1) == 0)
        ? ((static_cast<size_t>(M64) * static_cast<size_t>(N64)) >> 1)
        : (static_cast<size_t>(M64) * static_cast<size_t>(N64));
    const size_t blocks = (work + 255) / 256;
    TORCH_CHECK(blocks <= 2147483647ULL, "epilogue grid exceeds CUDA maxGridSize.x");

    if (out_fp32) {
        rescale_rowcol_bias_res_epilogue_kernel<true><<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
            c_f32.data_ptr<float>(), s_a.data_ptr<float>(), s_b.data_ptr<float>(),
            bias_ptr, bias_dt, res_ptr, c_f32.data_ptr<float>(), M64, N64);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return c_f32;
    } else {
        auto c_bf16 = torch::empty({M64, N64}, a_fp16.options().dtype(at::kBFloat16));
        rescale_rowcol_bias_res_epilogue_kernel<false><<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
            c_f32.data_ptr<float>(), s_a.data_ptr<float>(), s_b.data_ptr<float>(),
            bias_ptr, bias_dt, res_ptr, c_bf16.data_ptr<at::BFloat16>(), M64, N64);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return c_bf16;
    }
}

}

std::tuple<torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>> prepack_bf16_weight(
    const torch::Tensor& weight_nk,
    const std::string& mode,
    bool include_bwd) {
    TORCH_CHECK(weight_nk.is_cuda(), "weight_nk must be a CUDA tensor");
    TORCH_CHECK(weight_nk.scalar_type() == at::kBFloat16, "weight_nk must be torch.bfloat16");
    TORCH_CHECK(weight_nk.dim() == 2 && weight_nk.is_contiguous(), "weight_nk must be 2D contiguous [N, K]");
    const int64_t N64 = weight_nk.size(0);
    const int64_t K64 = weight_nk.size(1);
    TORCH_CHECK(N64 >= 1 && N64 <= MAX_DIM && K64 >= 1 && K64 <= MAX_DIM, "N, K must be within [1, 2^30]");

    c10::cuda::CUDAGuard device_guard(weight_nk.device());
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5), "requires SM 7.5 or newer");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (mode == "prescaled_vec32") {
        auto [w_nt_fp16, s_w_nt] = quantize_matrix_k32(weight_nk, false, 128, stream);
        if (!include_bwd) {
            return {w_nt_fp16, s_w_nt, c10::nullopt, c10::nullopt};
        }
        auto [w_nn_fp16, s_w_nn] = quantize_matrix_k32(weight_nk, true, 128, stream);
        return {w_nt_fp16, s_w_nt, w_nn_fp16, s_w_nn};
    } else if (mode == "rowcol_cublas") {
        auto [w_nt_fp16, s_w_nt] = quantize_rowscale(weight_nk, stream);
        if (!include_bwd) {
            return {w_nt_fp16, s_w_nt, c10::nullopt, c10::nullopt};
        }
        auto [w_nn_fp16, s_w_nn] = quantize_colscale_kn(weight_nk, stream);
        return {w_nt_fp16, s_w_nt, w_nn_fp16, s_w_nn};
    } else {
        TORCH_CHECK(false, "prepack_bf16_weight mode must be 'prescaled_vec32' or 'rowcol_cublas'");
    }
}

torch::Tensor turing_bf16_gemm_prepacked_b(
    const torch::Tensor& a,
    const torch::Tensor& b_fp16,
    const torch::Tensor& s_b,
    int64_t N64,
    bool transpose_b,
    const std::string& mode,
    const std::string& out_dtype) {
    TORCH_CHECK(a.is_cuda() && a.scalar_type() == at::kBFloat16 && a.dim() == 2 && a.is_contiguous(),
                "a must be 2D contiguous CUDA bfloat16");
    const int64_t M64 = a.size(0);
    const int64_t K64 = a.size(1);
    TORCH_CHECK(M64 >= 1 && M64 <= MAX_DIM && N64 >= 1 && N64 <= MAX_DIM && K64 >= 1 && K64 <= MAX_DIM,
                "M, N, K must be within [1, 2^30]");
    const bool out_fp32 = (out_dtype == "fp32");
    TORCH_CHECK(out_fp32 || out_dtype == "bf16", "out_dtype must be 'bf16' or 'fp32'");
    c10::cuda::CUDAGuard device_guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);

    if (mode == "prescaled_vec32") {
        int m_align = (M <= 64) ? 64 : 128;
        auto [a_fp16, s_a] = quantize_matrix_k32(a, false, m_align, stream);
        return run_prescaled_vec32_from_scaled(a_fp16, s_a, b_fp16, s_b, M, N, out_fp32, stream);
    } else if (mode == "rowcol_cublas") {
        auto [a_fp16, s_a] = quantize_rowscale(a, stream);
        return run_rowcol_cublas_from_scaled(a_fp16, s_a, b_fp16, s_b, transpose_b, out_fp32, stream);
    } else {
        TORCH_CHECK(false, "mode must be 'prescaled_vec32' or 'rowcol_cublas'");
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> turing_bf16_lora_linear_fwd(
    const torch::Tensor& x,
    const c10::optional<torch::Tensor>& w_nt_fp16_opt,
    const c10::optional<torch::Tensor>& s_w_nt_opt,
    const torch::Tensor& lora_a,
    const torch::Tensor& lora_b,
    const c10::optional<torch::Tensor>& bias_opt,
    double scaling_d,
    const std::string& mode,
    bool save_for_bwd) {

    TORCH_CHECK(x.is_cuda() && lora_a.is_cuda() && lora_b.is_cuda(),
                "x, lora_a, and lora_b must be CUDA tensors");
    TORCH_CHECK(x.device() == lora_a.device() && x.device() == lora_b.device(),
                "x, lora_a, and lora_b must be on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.is_contiguous(),
                "x must be 2D contiguous bfloat16 [M, K]");
    TORCH_CHECK(lora_a.dim() == 2 && lora_a.is_contiguous() && lora_b.dim() == 2 && lora_b.is_contiguous(),
                "lora_a [r, K] and lora_b [N, r] must be 2D contiguous");

    const int64_t M64 = x.size(0);
    const int64_t K64 = x.size(1);
    const int64_t R64 = lora_a.size(0);
    const int64_t N64 = lora_b.size(0);
    TORCH_CHECK(lora_a.size(1) == K64, "lora_a inner K mismatch against x");
    TORCH_CHECK(lora_b.size(1) == R64, "lora_b rank r mismatch against lora_a");
    TORCH_CHECK(M64 >= 1 && M64 <= MAX_DIM && N64 >= 1 && N64 <= MAX_DIM &&
                K64 >= 1 && K64 <= MAX_DIM && R64 >= 1 && R64 <= 4096,
                "M, N, K, r out of bounds");

    const bool has_base = w_nt_fp16_opt.has_value() && w_nt_fp16_opt->defined();
    if (has_base) {
        TORCH_CHECK(s_w_nt_opt.has_value() && s_w_nt_opt->defined(), "s_w_nt required when w_nt_fp16 is provided");
        TORCH_CHECK(mode == "rowcol_cublas" || mode == "prescaled_vec32",
                    "mode must be 'rowcol_cublas' or 'prescaled_vec32'");
    }

    const void* bias_ptr = nullptr;
    LoRADtype bias_dt = LoRADtype::BF16;
    if (bias_opt.has_value() && bias_opt->defined()) {
        const auto& b = *bias_opt;
        TORCH_CHECK(b.is_cuda() && b.device() == x.device() && b.is_contiguous() && b.numel() == N64,
                    "bias must be contiguous CUDA 1D tensor of length N");
        bias_dt = parse_lora_dtype(b.scalar_type());
        bias_ptr = b.data_ptr();
    }

    c10::cuda::CUDAGuard device_guard(x.device());
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5), "requires SM 7.5 or newer");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();

    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);
    const int r = static_cast<int>(R64);
    const int r_pad = ((r + 7) / 8) * 8;
    const float scaling = static_cast<float>(scaling_d);
    const float one = 1.0f;
    const float zero = 0.0f;

    // 1. Lossless 2^E row-scaling of x [M, K] — shared across Base and LoRA (and saved for backward dA!)
    auto [x_fp16, s_x] = quantize_rowscale(x, stream);

    // 2. Pack LoRA A [r, K] -> [r_pad, K] and LoRA B [N, r] -> [N, r_pad]
    auto [a_fp16, s_a] = quantize_lora_rowscale_padded(lora_a, r_pad, K, stream);
    auto [b_fp16, s_b] = quantize_lora_rowscale_padded(lora_b, N, r_pad, stream);

    // 3. LoRA GEMM 1: u_raw_f32 [M, r_pad] = x_fp16 [M, K] @ a_fp16 [r_pad, K].T
    auto u_raw_f32 = torch::empty({M64, static_cast<int64_t>(r_pad)}, x.options().dtype(at::kFloat));
    TORCH_CHECK(
        cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            r_pad, M, K,
            &one,
            a_fp16.data_ptr<at::Half>(), CUDA_R_16F, K,
            x_fp16.data_ptr<at::Half>(), CUDA_R_16F, K,
            &zero,
            u_raw_f32.data_ptr<float>(), CUDA_R_32F, r_pad,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
        "cublasGemmEx failed in LoRA fwd x @ A.T");

    auto u_f32 = save_for_bwd ? torch::empty({M64, R64}, x.options().dtype(at::kFloat))
                              : torch::empty({0}, x.options().dtype(at::kFloat));
    auto u_fp16 = torch::empty({M64, static_cast<int64_t>(r_pad)}, x.options().dtype(at::kHalf));
    auto s_u = torch::empty({M64}, x.options().dtype(at::kFloat));

    finalize_and_pack_u_rowscale_kernel<<<static_cast<unsigned int>(M), 64, 0, stream>>>(
        u_raw_f32.data_ptr<float>(),
        s_x.data_ptr<float>(),
        s_a.data_ptr<float>(),
        1.0f,
        save_for_bwd ? u_f32.data_ptr<float>() : nullptr,
        reinterpret_cast<half*>(u_fp16.data_ptr<at::Half>()),
        s_u.data_ptr<float>(),
        M, r, r_pad);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // 4. LoRA GEMM 2: lora_f32 [M, N] = u_fp16 [M, r_pad] @ b_fp16 [N, r_pad].T
    auto lora_f32 = torch::empty({M64, N64}, x.options().dtype(at::kFloat));
    TORCH_CHECK(
        cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, r_pad,
            &one,
            b_fp16.data_ptr<at::Half>(), CUDA_R_16F, r_pad,
            u_fp16.data_ptr<at::Half>(), CUDA_R_16F, r_pad,
            &zero,
            lora_f32.data_ptr<float>(), CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
        "cublasGemmEx failed in LoRA fwd u @ B.T");

    // 5. Base GEMM (if present) + fused single-pass BF16 epilogue
    torch::Tensor c_base_f32;
    torch::Tensor y_base_bf16;
    const float* c_base_ptr = nullptr;
    const uint16_t* y_base_ptr = nullptr;
    const float* s_w_ptr = nullptr;

    if (has_base) {
        if (mode == "rowcol_cublas") {
            c_base_f32 = torch::empty({M64, N64}, x.options().dtype(at::kFloat));
            TORCH_CHECK(
                cublasGemmEx(
                    handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    N, M, K,
                    &one,
                    w_nt_fp16_opt->data_ptr<at::Half>(), CUDA_R_16F, K,
                    x_fp16.data_ptr<at::Half>(), CUDA_R_16F, K,
                    &zero,
                    c_base_f32.data_ptr<float>(), CUDA_R_32F, N,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
                "cublasGemmEx failed in LoRA base fwd");
            c_base_ptr = c_base_f32.data_ptr<float>();
            s_w_ptr = s_w_nt_opt->data_ptr<float>();
        } else {
            int m_align = (M <= 64) ? 64 : 128;
            auto [a_k32, s_a_k32] = quantize_matrix_k32(x, false, m_align, stream);
            y_base_bf16 = run_prescaled_vec32_from_scaled(
                a_k32, s_a_k32, *w_nt_fp16_opt, *s_w_nt_opt, M, N, false, stream);
            y_base_ptr = reinterpret_cast<const uint16_t*>(y_base_bf16.data_ptr<at::BFloat16>());
        }
    }

    auto out_bf16 = torch::empty({M64, N64}, x.options());
    const size_t total = static_cast<size_t>(M) * N;
    const size_t blocks = (total + 255) / 256;
    TORCH_CHECK(blocks <= 2147483647ULL, "LoRA epilogue grid exceeds CUDA maxGridSize.x");

    fused_base_lora_epilogue_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        c_base_ptr,
        y_base_ptr,
        s_x.data_ptr<float>(),
        s_w_ptr,
        lora_f32.data_ptr<float>(),
        s_u.data_ptr<float>(),
        s_b.data_ptr<float>(),
        scaling,
        bias_ptr,
        bias_dt,
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr<at::BFloat16>()),
        M, N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (!save_for_bwd) {
        auto empty_h = torch::empty({0}, x.options().dtype(at::kHalf));
        auto empty_f = torch::empty({0}, x.options().dtype(at::kFloat));
        return {out_bf16, empty_h, empty_f, u_f32};
    }
    return {out_bf16, x_fp16, s_x, u_f32};
}

std::tuple<c10::optional<torch::Tensor>, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>>
turing_bf16_lora_linear_bwd(
    const torch::Tensor& dy,
    const torch::Tensor& x_fp16,
    const torch::Tensor& s_x,
    const torch::Tensor& u_f32,
    const c10::optional<torch::Tensor>& w_nn_fp16_opt,
    const c10::optional<torch::Tensor>& s_w_nn_opt,
    const torch::Tensor& lora_a,
    const torch::Tensor& lora_b,
    double scaling_d,
    const std::string& mode,
    bool need_dx,
    bool need_da,
    bool need_db) {

    TORCH_CHECK(dy.is_cuda() && dy.scalar_type() == at::kBFloat16 && dy.dim() == 2 && dy.is_contiguous(),
                "dy must be 2D contiguous CUDA bfloat16 [M, N]");
    const int64_t M64 = dy.size(0);
    const int64_t N64 = dy.size(1);
    const int64_t R64 = lora_a.size(0);
    const int64_t K64 = lora_a.size(1);

    c10::cuda::CUDAGuard device_guard(dy.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();

    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);
    const int r = static_cast<int>(R64);
    const int r_pad = ((r + 7) / 8) * 8;
    const float scaling = static_cast<float>(scaling_d);
    const float one = 1.0f;
    const float zero = 0.0f;

    if (!need_dx && !need_da && !need_db) {
        return {c10::nullopt, c10::nullopt, c10::nullopt};
    }

    // 1. Lossless 2^E row-scaling of dY [M, N] — shared across Base dX, LoRA dB, and LoRA dU!
    auto [dy_fp16, s_dy] = quantize_rowscale(dy, stream);

    c10::optional<torch::Tensor> grad_b_opt = c10::nullopt;
    c10::optional<torch::Tensor> grad_a_opt = c10::nullopt;
    c10::optional<torch::Tensor> grad_x_opt = c10::nullopt;

    // 2. dLoRA_B [N, r] = scaling * dY.T @ U
    if (need_db) {
        auto v_fp16 = torch::empty({M64, static_cast<int64_t>(r_pad)}, dy.options().dtype(at::kHalf));
        auto s_v_col = torch::empty({static_cast<int64_t>(r_pad)}, dy.options().dtype(at::kFloat));
        pack_mr_colscale_kernel<<<static_cast<unsigned int>(r_pad), 256, 0, stream>>>(
            u_f32.data_ptr<float>(), r,
            s_dy.data_ptr<float>(), nullptr, nullptr, scaling,
            reinterpret_cast<half*>(v_fp16.data_ptr<at::Half>()),
            s_v_col.data_ptr<float>(),
            M, r, r_pad);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        auto db_raw_f32 = torch::empty({N64, static_cast<int64_t>(r_pad)}, dy.options().dtype(at::kFloat));
        TORCH_CHECK(
            cublasGemmEx(
                handle, CUBLAS_OP_N, CUBLAS_OP_T,
                r_pad, N, M,
                &one,
                v_fp16.data_ptr<at::Half>(), CUDA_R_16F, r_pad,
                dy_fp16.data_ptr<at::Half>(), CUDA_R_16F, N,
                &zero,
                db_raw_f32.data_ptr<float>(), CUDA_R_32F, r_pad,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
            "cublasGemmEx failed in LoRA bwd dB");

        auto grad_b = torch::empty({N64, R64}, lora_b.options());
        LoRADtype b_dt = parse_lora_dtype(lora_b.scalar_type());
        const size_t b_tot = static_cast<size_t>(N) * r;
        rescale_lora_grad_cast_kernel<<<static_cast<unsigned int>((b_tot + 255) / 256), 256, 0, stream>>>(
            db_raw_f32.data_ptr<float>(), r_pad,
            s_v_col.data_ptr<float>(), true,
            grad_b.data_ptr(), b_dt, N, r);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        grad_b_opt = grad_b;
    }

    // 3. Intermediate dU_raw [M, r_pad] = dy_fp16 [M, N] @ b_col_fp16 [N, r_pad]
    torch::Tensor du_raw_f32;
    torch::Tensor s_b_col;
    if (need_dx || need_da) {
        auto b_col_fp16 = torch::empty({N64, static_cast<int64_t>(r_pad)}, dy.options().dtype(at::kHalf));
        s_b_col = torch::empty({static_cast<int64_t>(r_pad)}, dy.options().dtype(at::kFloat));
        LoRADtype b_dt = parse_lora_dtype(lora_b.scalar_type());
        pack_lora_b_colscale_kernel<<<static_cast<unsigned int>(r_pad), 256, 0, stream>>>(
            lora_b.data_ptr(), b_dt,
            reinterpret_cast<half*>(b_col_fp16.data_ptr<at::Half>()),
            s_b_col.data_ptr<float>(),
            N, r, r_pad);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        du_raw_f32 = torch::empty({M64, static_cast<int64_t>(r_pad)}, dy.options().dtype(at::kFloat));
        TORCH_CHECK(
            cublasGemmEx(
                handle, CUBLAS_OP_N, CUBLAS_OP_N,
                r_pad, M, N,
                &one,
                b_col_fp16.data_ptr<at::Half>(), CUDA_R_16F, r_pad,
                dy_fp16.data_ptr<at::Half>(), CUDA_R_16F, N,
                &zero,
                du_raw_f32.data_ptr<float>(), CUDA_R_32F, r_pad,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
            "cublasGemmEx failed in LoRA bwd dU");
    }

    // 4. dLoRA_A [r, K] = dU.T @ X (reusing saved x_fp16, s_x!)
    if (need_da) {
        auto w_fp16 = torch::empty({M64, static_cast<int64_t>(r_pad)}, dy.options().dtype(at::kHalf));
        auto s_w_col = torch::empty({static_cast<int64_t>(r_pad)}, dy.options().dtype(at::kFloat));
        pack_mr_colscale_kernel<<<static_cast<unsigned int>(r_pad), 256, 0, stream>>>(
            du_raw_f32.data_ptr<float>(), r_pad,
            s_dy.data_ptr<float>(), s_x.data_ptr<float>(), s_b_col.data_ptr<float>(), scaling,
            reinterpret_cast<half*>(w_fp16.data_ptr<at::Half>()),
            s_w_col.data_ptr<float>(),
            M, r, r_pad);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        auto da_raw_f32 = torch::empty({static_cast<int64_t>(r_pad), K64}, dy.options().dtype(at::kFloat));
        TORCH_CHECK(
            cublasGemmEx(
                handle, CUBLAS_OP_N, CUBLAS_OP_T,
                K, r_pad, M,
                &one,
                x_fp16.data_ptr<at::Half>(), CUDA_R_16F, K,
                w_fp16.data_ptr<at::Half>(), CUDA_R_16F, r_pad,
                &zero,
                da_raw_f32.data_ptr<float>(), CUDA_R_32F, K,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
            "cublasGemmEx failed in LoRA bwd dA");

        auto grad_a = torch::empty({R64, K64}, lora_a.options());
        LoRADtype a_dt = parse_lora_dtype(lora_a.scalar_type());
        const size_t a_tot = static_cast<size_t>(r) * K;
        rescale_lora_grad_cast_kernel<<<static_cast<unsigned int>((a_tot + 255) / 256), 256, 0, stream>>>(
            da_raw_f32.data_ptr<float>(), K,
            s_w_col.data_ptr<float>(), false,
            grad_a.data_ptr(), a_dt, r, K);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        grad_a_opt = grad_a;
    }

    // 5. dX [M, K] = dY @ W_base + dU @ A (reusing dy_fp16, s_dy and fusing epilogue!)
    if (need_dx) {
        auto du_fp16 = torch::empty({M64, static_cast<int64_t>(r_pad)}, dy.options().dtype(at::kHalf));
        auto s_du_row = torch::empty({M64}, dy.options().dtype(at::kFloat));
        finalize_and_pack_u_rowscale_kernel<<<static_cast<unsigned int>(M), 64, 0, stream>>>(
            du_raw_f32.data_ptr<float>(),
            s_dy.data_ptr<float>(),
            s_b_col.data_ptr<float>(),
            scaling,
            nullptr,
            reinterpret_cast<half*>(du_fp16.data_ptr<at::Half>()),
            s_du_row.data_ptr<float>(),
            M, r, r_pad);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        auto a_col_fp16 = torch::empty({static_cast<int64_t>(r_pad), K64}, dy.options().dtype(at::kHalf));
        auto s_a_col = torch::empty({K64}, dy.options().dtype(at::kFloat));
        LoRADtype a_dt = parse_lora_dtype(lora_a.scalar_type());
        pack_lora_a_colscale_kernel<<<static_cast<unsigned int>((K + 255) / 256), 256, 0, stream>>>(
            lora_a.data_ptr(), a_dt,
            reinterpret_cast<half*>(a_col_fp16.data_ptr<at::Half>()),
            s_a_col.data_ptr<float>(),
            r, r_pad, K);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        auto dx_lora_f32 = torch::empty({M64, K64}, dy.options().dtype(at::kFloat));
        TORCH_CHECK(
            cublasGemmEx(
                handle, CUBLAS_OP_N, CUBLAS_OP_N,
                K, M, r_pad,
                &one,
                a_col_fp16.data_ptr<at::Half>(), CUDA_R_16F, K,
                du_fp16.data_ptr<at::Half>(), CUDA_R_16F, r_pad,
                &zero,
                dx_lora_f32.data_ptr<float>(), CUDA_R_32F, K,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
            "cublasGemmEx failed in LoRA bwd dX_lora");

        const bool has_base = w_nn_fp16_opt.has_value() && w_nn_fp16_opt->defined();
        torch::Tensor dx_base_f32;
        torch::Tensor dx_base_bf16;
        const float* dx_base_ptr = nullptr;
        const uint16_t* dx_base_bf16_ptr = nullptr;
        const float* s_w_nn_ptr = nullptr;

        if (has_base) {
            TORCH_CHECK(s_w_nn_opt.has_value() && s_w_nn_opt->defined(),
                        "s_w_nn required when w_nn_fp16 is provided in backward");
            if (mode == "rowcol_cublas") {
                dx_base_f32 = torch::empty({M64, K64}, dy.options().dtype(at::kFloat));
                TORCH_CHECK(
                    cublasGemmEx(
                        handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        K, M, N,
                        &one,
                        w_nn_fp16_opt->data_ptr<at::Half>(), CUDA_R_16F, K,
                        dy_fp16.data_ptr<at::Half>(), CUDA_R_16F, N,
                        &zero,
                        dx_base_f32.data_ptr<float>(), CUDA_R_32F, K,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
                    "cublasGemmEx failed in LoRA base dX");
                dx_base_ptr = dx_base_f32.data_ptr<float>();
                s_w_nn_ptr = s_w_nn_opt->data_ptr<float>();
            } else {
                int m_align = (M <= 64) ? 64 : 128;
                auto [dy_k32, s_dy_k32] = quantize_matrix_k32(dy, false, m_align, stream);
                dx_base_bf16 = run_prescaled_vec32_from_scaled(
                    dy_k32, s_dy_k32, *w_nn_fp16_opt, *s_w_nn_opt, M, K, false, stream);
                dx_base_bf16_ptr = reinterpret_cast<const uint16_t*>(dx_base_bf16.data_ptr<at::BFloat16>());
            }
        }

        auto grad_x = torch::empty({M64, K64}, dy.options());
        const size_t total = static_cast<size_t>(M) * K;
        const size_t blocks = (total + 255) / 256;
        TORCH_CHECK(blocks <= 2147483647ULL, "LoRA dX epilogue grid exceeds CUDA maxGridSize.x");

        fused_base_lora_epilogue_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
            dx_base_ptr,
            dx_base_bf16_ptr,
            s_dy.data_ptr<float>(),
            s_w_nn_ptr,
            dx_lora_f32.data_ptr<float>(),
            s_du_row.data_ptr<float>(),
            s_a_col.data_ptr<float>(),
            1.0f,
            nullptr,
            LoRADtype::BF16,
            reinterpret_cast<__nv_bfloat16*>(grad_x.data_ptr<at::BFloat16>()),
            M, K);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        grad_x_opt = grad_x;
    }

    return {grad_x_opt, grad_a_opt, grad_b_opt};
}

torch::Tensor turing_bf16_gemm(
    const torch::Tensor& a,
    const torch::Tensor& b,
    bool transpose_b,
    const std::string& mode,
    const std::string& out_dtype) {

    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "a and b must be CUDA tensors");
    TORCH_CHECK(a.device() == b.device(), "a and b must be on the same CUDA device");
    TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16, "a and b must have dtype torch.bfloat16");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "a and b must be 2D tensors");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "a and b must be contiguous");

    const int64_t M64 = a.size(0);
    const int64_t K64 = a.size(1);
    const int64_t b_k = transpose_b ? b.size(1) : b.size(0);
    const int64_t N64 = transpose_b ? b.size(0) : b.size(1);
    TORCH_CHECK(K64 == b_k, "inner K dimension mismatch between a and b");
    TORCH_CHECK(M64 >= 1 && M64 <= MAX_DIM && N64 >= 1 && N64 <= MAX_DIM && K64 >= 1 && K64 <= MAX_DIM,
                "M, N, K must be within [1, 2^30]");

    const bool out_fp32 = (out_dtype == "fp32");
    TORCH_CHECK(out_fp32 || out_dtype == "bf16", "out_dtype must be 'bf16' or 'fp32'");
    TORCH_CHECK(
        mode == "vec32" || mode == "tile" || mode == "prescaled_vec32" || mode == "rowcol_cublas",
        "mode must be 'vec32', 'tile', 'prescaled_vec32', or 'rowcol_cublas'");

    c10::cuda::CUDAGuard device_guard(a.device());
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5),
                "turing_bf16_gemm requires SM 7.5 or newer");

    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (mode == "prescaled_vec32") {
        int m_align = (M <= 64) ? 64 : 128;
        int n_align = (M <= 64) ? 64 : 128;
        auto [a_fp16, s_a] = quantize_matrix_k32(a, false, m_align, stream);
        auto [b_nk_fp16, s_b] = quantize_matrix_k32(b, !transpose_b, n_align, stream);
        return run_prescaled_vec32_from_scaled(a_fp16, s_a, b_nk_fp16, s_b, M, N, out_fp32, stream);
    }

    if (mode == "rowcol_cublas") {
        auto [a_fp16, s_a] = quantize_rowscale(a, stream);
        auto [b_fp16, s_b] = transpose_b ? quantize_rowscale(b, stream) : quantize_colscale_kn(b, stream);
        return run_rowcol_cublas_from_scaled(a_fp16, s_a, b_fp16, s_b, transpose_b, out_fp32, stream);
    }

    const bool is_vec32 = (mode == "vec32");
    auto out_options = a.options().dtype(out_fp32 ? at::kFloat : at::kBFloat16);
    torch::Tensor c = torch::empty({M64, N64}, out_options);

    const uint16_t* a_ptr = reinterpret_cast<const uint16_t*>(a.data_ptr<at::BFloat16>());
    const uint16_t* b_ptr = reinterpret_cast<const uint16_t*>(b.data_ptr<at::BFloat16>());
    void* c_ptr = c.data_ptr();

    const bool aligned_a = ((reinterpret_cast<uintptr_t>(a_ptr) % 16) == 0) && ((K % 8) == 0);
    const int b_inner = transpose_b ? K : N;
    const bool aligned_b = ((reinterpret_cast<uintptr_t>(b_ptr) % 16) == 0) && ((b_inner % 8) == 0);

    if (transpose_b) {
        if (out_fp32) {
            dispatch_fused_kernel<true, true>(a_ptr, b_ptr, c_ptr, M, N, K, is_vec32, aligned_a, aligned_b, stream);
        } else {
            dispatch_fused_kernel<true, false>(a_ptr, b_ptr, c_ptr, M, N, K, is_vec32, aligned_a, aligned_b, stream);
        }
    } else {
        if (out_fp32) {
            dispatch_fused_kernel<false, true>(a_ptr, b_ptr, c_ptr, M, N, K, is_vec32, aligned_a, aligned_b, stream);
        } else {
            dispatch_fused_kernel<false, false>(a_ptr, b_ptr, c_ptr, M, N, K, is_vec32, aligned_a, aligned_b, stream);
        }
    }

    return c;
}

std::tuple<torch::Tensor, torch::Tensor> pack_bf16_rowscale_ext(const torch::Tensor& x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() >= 1 && x.is_contiguous(),
                "x must be a contiguous CUDA bfloat16 tensor with dim >= 1");
    const int64_t cols64 = x.size(-1);
    TORCH_CHECK(cols64 >= 1 && cols64 <= MAX_DIM, "K must be within [1, 2^30]");
    const int64_t rows64 = x.numel() / cols64;
    TORCH_CHECK(rows64 >= 1 && rows64 <= MAX_DIM, "rows must be within [1, 2^30]");

    c10::cuda::CUDAGuard device_guard(x.device());
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5), "requires SM 7.5 or newer");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto x_2d = x.view({rows64, cols64});
    auto [fp16_2d, s_1d] = quantize_rowscale(x_2d, stream);
    auto batch_sizes = x.sizes().slice(0, x.dim() - 1);
    return {fp16_2d.view(x.sizes()), s_1d.view(batch_sizes)};
}

std::tuple<torch::Tensor, torch::Tensor> fused_rmsnorm_pack_bf16_ext(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    double eps) {

    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "x and weight must be CUDA tensors");
    TORCH_CHECK(x.device() == weight.device(), "x and weight must be on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16,
                "x and weight must be torch.bfloat16");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(), "x and weight must be contiguous");
    TORCH_CHECK(weight.dim() == 1 && x.dim() >= 1 && x.size(-1) == weight.size(0),
                "weight shape must match x.size(-1)");

    const int64_t cols64 = x.size(-1);
    TORCH_CHECK(cols64 >= 1 && cols64 <= MAX_DIM, "cols must be within [1, 2^30]");
    const int64_t rows64 = x.numel() / cols64;
    TORCH_CHECK(rows64 >= 1 && rows64 <= MAX_DIM, "rows must be within [1, 2^30]");

    c10::cuda::CUDAGuard device_guard(x.device());
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5), "requires SM 7.5 or newer");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto out_fp16 = torch::empty_like(x, x.options().dtype(at::kHalf));
    auto s_x = torch::empty(x.sizes().slice(0, x.dim() - 1), x.options().dtype(at::kFloat));

    const uint16_t* x_ptr = reinterpret_cast<const uint16_t*>(x.data_ptr<at::BFloat16>());
    const uint16_t* w_ptr = reinterpret_cast<const uint16_t*>(weight.data_ptr<at::BFloat16>());
    half* out_ptr = reinterpret_cast<half*>(out_fp16.data_ptr<at::Half>());
    float* s_ptr = s_x.data_ptr<float>();

    const bool aligned8 = ((cols64 % 8) == 0) &&
                          ((reinterpret_cast<uintptr_t>(x_ptr) % 16u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(w_ptr) % 16u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(out_ptr) % 16u) == 0u);

    if (aligned8) {
        fused_rmsnorm_pack_bf16_vec8_kernel<<<static_cast<unsigned int>(rows64), 256, 0, stream>>>(
            x_ptr, w_ptr, out_ptr, s_ptr, rows64, cols64, static_cast<float>(eps));
    } else {
        fused_rmsnorm_pack_bf16_scalar_kernel<<<static_cast<unsigned int>(rows64), 256, 0, stream>>>(
            x_ptr, w_ptr, out_ptr, s_ptr, rows64, cols64, static_cast<float>(eps));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_fp16, s_x};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fused_residual_rmsnorm_pack_bf16_ext(
    const torch::Tensor& x,
    const torch::Tensor& delta,
    const torch::Tensor& weight,
    double eps) {

    TORCH_CHECK(x.is_cuda() && delta.is_cuda() && weight.is_cuda(),
                "x, delta, and weight must be CUDA tensors");
    TORCH_CHECK(x.device() == delta.device() && x.device() == weight.device(),
                "x, delta, and weight must be on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && delta.scalar_type() == at::kBFloat16 &&
                weight.scalar_type() == at::kBFloat16,
                "x, delta, and weight must be torch.bfloat16");
    TORCH_CHECK(x.sizes() == delta.sizes(), "x and delta must have identical shapes");
    TORCH_CHECK(x.is_contiguous() && delta.is_contiguous() && weight.is_contiguous(),
                "x, delta, and weight must be contiguous");
    TORCH_CHECK(weight.dim() == 1 && x.dim() >= 1 && x.size(-1) == weight.size(0),
                "weight shape must match x.size(-1)");

    const int64_t cols64 = x.size(-1);
    TORCH_CHECK(cols64 >= 1 && cols64 <= MAX_DIM, "cols must be within [1, 2^30]");
    const int64_t rows64 = x.numel() / cols64;
    TORCH_CHECK(rows64 >= 1 && rows64 <= MAX_DIM, "rows must be within [1, 2^30]");

    c10::cuda::CUDAGuard device_guard(x.device());
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5), "requires SM 7.5 or newer");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto res_out = torch::empty_like(x);
    auto out_fp16 = torch::empty_like(x, x.options().dtype(at::kHalf));
    auto s_x = torch::empty(x.sizes().slice(0, x.dim() - 1), x.options().dtype(at::kFloat));

    const uint16_t* x_ptr = reinterpret_cast<const uint16_t*>(x.data_ptr<at::BFloat16>());
    const uint16_t* d_ptr = reinterpret_cast<const uint16_t*>(delta.data_ptr<at::BFloat16>());
    const uint16_t* w_ptr = reinterpret_cast<const uint16_t*>(weight.data_ptr<at::BFloat16>());
    uint16_t* res_ptr = reinterpret_cast<uint16_t*>(res_out.data_ptr<at::BFloat16>());
    half* out_ptr = reinterpret_cast<half*>(out_fp16.data_ptr<at::Half>());
    float* s_ptr = s_x.data_ptr<float>();

    const bool aligned8 = ((cols64 % 8) == 0) &&
                          ((reinterpret_cast<uintptr_t>(x_ptr) % 16u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(d_ptr) % 16u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(w_ptr) % 16u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(res_ptr) % 16u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(out_ptr) % 16u) == 0u);

    if (aligned8) {
        fused_residual_rmsnorm_pack_bf16_vec8_kernel<<<static_cast<unsigned int>(rows64), 256, 0, stream>>>(
            x_ptr, d_ptr, w_ptr, res_ptr, out_ptr, s_ptr, rows64, cols64, static_cast<float>(eps));
    } else {
        fused_residual_rmsnorm_pack_bf16_scalar_kernel<<<static_cast<unsigned int>(rows64), 256, 0, stream>>>(
            x_ptr, d_ptr, w_ptr, res_ptr, out_ptr, s_ptr, rows64, cols64, static_cast<float>(eps));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {res_out, out_fp16, s_x};
}

std::tuple<torch::Tensor, torch::Tensor> fused_swiglu_pack_bf16_ext(
    const torch::Tensor& gate,
    const torch::Tensor& up) {

    TORCH_CHECK(gate.is_cuda() && up.is_cuda(), "gate and up must be CUDA tensors");
    TORCH_CHECK(gate.device() == up.device(), "gate and up must be on the same CUDA device");
    TORCH_CHECK(gate.scalar_type() == at::kBFloat16 && up.scalar_type() == at::kBFloat16,
                "gate and up must be torch.bfloat16");
    TORCH_CHECK(gate.sizes() == up.sizes() && gate.dim() >= 1,
                "gate and up must have identical shapes with dim >= 1");
    TORCH_CHECK(gate.is_contiguous() && up.is_contiguous(), "gate and up must be contiguous");

    const int64_t cols64 = gate.size(-1);
    TORCH_CHECK(cols64 >= 1 && cols64 <= MAX_DIM, "cols must be within [1, 2^30]");
    const int64_t rows64 = gate.numel() / cols64;
    TORCH_CHECK(rows64 >= 1 && rows64 <= MAX_DIM, "rows must be within [1, 2^30]");

    c10::cuda::CUDAGuard device_guard(gate.device());
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5), "requires SM 7.5 or newer");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto out_fp16 = torch::empty_like(gate, gate.options().dtype(at::kHalf));
    auto s_act = torch::empty(gate.sizes().slice(0, gate.dim() - 1), gate.options().dtype(at::kFloat));

    const uint16_t* g_ptr = reinterpret_cast<const uint16_t*>(gate.data_ptr<at::BFloat16>());
    const uint16_t* u_ptr = reinterpret_cast<const uint16_t*>(up.data_ptr<at::BFloat16>());
    half* out_ptr = reinterpret_cast<half*>(out_fp16.data_ptr<at::Half>());
    float* s_ptr = s_act.data_ptr<float>();

    const bool aligned8 = ((cols64 % 8) == 0) &&
                          ((reinterpret_cast<uintptr_t>(g_ptr) % 16u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(u_ptr) % 16u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(out_ptr) % 16u) == 0u);

    if (aligned8 && cols64 <= 4096) {
        fused_swiglu_pack_bf16_reg_kernel<256, 2><<<static_cast<unsigned int>(rows64), 256, 0, stream>>>(
            g_ptr, u_ptr, out_ptr, s_ptr, rows64, cols64);
    } else if (aligned8 && cols64 <= 16384) {
        fused_swiglu_pack_bf16_reg_kernel<512, 4><<<static_cast<unsigned int>(rows64), 512, 0, stream>>>(
            g_ptr, u_ptr, out_ptr, s_ptr, rows64, cols64);
    } else {
        fused_swiglu_pack_bf16_stream_kernel<<<static_cast<unsigned int>(rows64), 256, 0, stream>>>(
            g_ptr, u_ptr, out_ptr, s_ptr, rows64, cols64, aligned8);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_fp16, s_act};
}

std::tuple<torch::Tensor, torch::Tensor> fused_transpose_bhsd_pack_bf16_ext(
    const torch::Tensor& x_bhsd) {

    TORCH_CHECK(x_bhsd.is_cuda() && x_bhsd.scalar_type() == at::kBFloat16 && x_bhsd.dim() == 4,
                "x_bhsd must be a 4D [B, H, S, D] CUDA bfloat16 tensor");
    TORCH_CHECK(x_bhsd.stride(3) == 1, "x_bhsd must have contiguous last dim (stride(3) == 1)");

    const int64_t B = x_bhsd.size(0);
    const int64_t H = x_bhsd.size(1);
    const int64_t S = x_bhsd.size(2);
    const int64_t D = x_bhsd.size(3);
    const int64_t rows64 = B * S;
    const int64_t cols64 = H * D;
    TORCH_CHECK(rows64 >= 1 && rows64 <= MAX_DIM && cols64 >= 1 && cols64 <= MAX_DIM,
                "B*S and H*D must be within [1, 2^30]");

    c10::cuda::CUDAGuard device_guard(x_bhsd.device());
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5), "requires SM 7.5 or newer");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto out_fp16 = torch::empty({B, S, cols64}, x_bhsd.options().dtype(at::kHalf));
    auto s_x = torch::empty({B, S}, x_bhsd.options().dtype(at::kFloat));

    const uint16_t* x_ptr = reinterpret_cast<const uint16_t*>(x_bhsd.data_ptr<at::BFloat16>());
    half* out_ptr = reinterpret_cast<half*>(out_fp16.data_ptr<at::Half>());
    float* s_ptr = s_x.data_ptr<float>();

    const int64_t sb = x_bhsd.stride(0);
    const int64_t sh = x_bhsd.stride(1);
    const int64_t ss = x_bhsd.stride(2);
    const bool aligned8 = ((D % 8) == 0) &&
                          ((reinterpret_cast<uintptr_t>(x_ptr) % 16u) == 0u) &&
                          ((sb % 8) == 0) && ((sh % 8) == 0) && ((ss % 8) == 0);

    fused_transpose_bhsd_pack_bf16_kernel<<<static_cast<unsigned int>(rows64), 256, 0, stream>>>(
        x_ptr, out_ptr, s_ptr, sb, sh, ss, S, H, D, rows64, aligned8);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_fp16, s_x};
}

torch::Tensor turing_bf16_linear_prepacked_x_ext(
    const torch::Tensor& x_fp16,
    const torch::Tensor& s_x,
    const torch::Tensor& b_fp16,
    const torch::Tensor& s_b,
    const c10::optional<torch::Tensor>& bias_opt,
    const c10::optional<torch::Tensor>& res_opt,
    bool transpose_b,
    const std::string& out_dtype) {

    TORCH_CHECK(x_fp16.is_cuda() && s_x.is_cuda() && b_fp16.is_cuda() && s_b.is_cuda(),
                "x_fp16, s_x, b_fp16, and s_b must be CUDA tensors");
    TORCH_CHECK(x_fp16.device() == s_x.device() && x_fp16.device() == b_fp16.device() && x_fp16.device() == s_b.device(),
                "x_fp16, s_x, b_fp16, and s_b must be on the same CUDA device");
    TORCH_CHECK(x_fp16.scalar_type() == at::kHalf && x_fp16.dim() == 2 && x_fp16.is_contiguous(),
                "x_fp16 must be 2D contiguous CUDA float16 [M, K]");
    TORCH_CHECK(b_fp16.scalar_type() == at::kHalf && b_fp16.dim() == 2 && b_fp16.is_contiguous(),
                "b_fp16 must be 2D contiguous CUDA float16");
    TORCH_CHECK(s_x.scalar_type() == at::kFloat && s_x.is_contiguous(),
                "s_x must be contiguous CUDA float32");
    TORCH_CHECK(s_b.scalar_type() == at::kFloat && s_b.is_contiguous(),
                "s_b must be contiguous CUDA float32");

    const int64_t M64 = x_fp16.size(0);
    const int64_t K64 = x_fp16.size(1);
    const int64_t b_k = transpose_b ? b_fp16.size(1) : b_fp16.size(0);
    const int64_t N64 = transpose_b ? b_fp16.size(0) : b_fp16.size(1);
    TORCH_CHECK(K64 == b_k, "inner K dimension mismatch between x_fp16 and b_fp16");
    TORCH_CHECK(M64 >= 1 && M64 <= MAX_DIM && N64 >= 1 && N64 <= MAX_DIM && K64 >= 1 && K64 <= MAX_DIM,
                "M, N, K must be within [1, 2^30]");
    TORCH_CHECK(s_x.numel() == M64, "s_x numel must equal M");
    TORCH_CHECK(s_b.numel() == N64, "s_b numel must equal N");

    const bool out_fp32 = (out_dtype == "fp32");
    TORCH_CHECK(out_fp32 || out_dtype == "bf16", "out_dtype must be 'bf16' or 'fp32'");

    const void* bias_ptr = nullptr;
    LoRADtype bias_dt = LoRADtype::BF16;
    if (bias_opt.has_value() && bias_opt->defined()) {
        const auto& b = *bias_opt;
        TORCH_CHECK(b.is_cuda() && b.device() == x_fp16.device() && b.is_contiguous() && b.numel() == N64,
                    "bias must be contiguous CUDA tensor of length N");
        bias_dt = parse_lora_dtype(b.scalar_type());
        bias_ptr = b.data_ptr();
    }

    const void* res_ptr = nullptr;
    if (res_opt.has_value() && res_opt->defined()) {
        const auto& r = *res_opt;
        const auto expected_st = out_fp32 ? at::kFloat : at::kBFloat16;
        TORCH_CHECK(r.is_cuda() && r.device() == x_fp16.device() && r.is_contiguous() &&
                    r.scalar_type() == expected_st && r.numel() == M64 * N64,
                    "residual must be contiguous CUDA tensor matching output shape and dtype");
        res_ptr = r.data_ptr();
    }

    c10::cuda::CUDAGuard device_guard(x_fp16.device());
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5), "requires SM 7.5 or newer");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    return run_rowcol_cublas_bias_res_from_scaled(
        x_fp16, s_x, b_fp16, s_b, bias_ptr, bias_dt, res_ptr, transpose_b, out_fp32, stream);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> turing_bf16_qkv_prepacked_x_ext(
    const torch::Tensor& x_fp16,
    const torch::Tensor& s_x,
    const torch::Tensor& b_qkv_fp16,
    const torch::Tensor& s_b_qkv,
    const c10::optional<torch::Tensor>& bias_opt,
    int64_t n0,
    int64_t n1,
    int64_t n2) {

    TORCH_CHECK(x_fp16.is_cuda() && s_x.is_cuda() && b_qkv_fp16.is_cuda() && s_b_qkv.is_cuda(),
                "x_fp16, s_x, b_qkv_fp16, and s_b_qkv must be CUDA tensors");
    TORCH_CHECK(x_fp16.scalar_type() == at::kHalf && x_fp16.dim() == 2 && x_fp16.is_contiguous(),
                "x_fp16 must be 2D contiguous CUDA float16 [M, K]");
    TORCH_CHECK(b_qkv_fp16.scalar_type() == at::kHalf && b_qkv_fp16.dim() == 2 && b_qkv_fp16.is_contiguous(),
                "b_qkv_fp16 must be 2D contiguous CUDA float16 [N_qkv, K]");
    TORCH_CHECK(s_x.scalar_type() == at::kFloat && s_x.is_contiguous() &&
                s_b_qkv.scalar_type() == at::kFloat && s_b_qkv.is_contiguous(),
                "s_x and s_b_qkv must be contiguous CUDA float32");

    const int64_t M64 = x_fp16.size(0);
    const int64_t K64 = x_fp16.size(1);
    const int64_t N_tot = n0 + n1 + n2;
    TORCH_CHECK(n0 >= 1 && n1 >= 1 && n2 >= 1 && b_qkv_fp16.size(0) == N_tot && b_qkv_fp16.size(1) == K64,
                "b_qkv_fp16 shape mismatch against (n0 + n1 + n2, K)");
    TORCH_CHECK(M64 >= 1 && M64 <= MAX_DIM && N_tot <= MAX_DIM && K64 >= 1 && K64 <= MAX_DIM,
                "M, N_tot, K must be within [1, 2^30]");
    TORCH_CHECK(s_x.numel() == M64 && s_b_qkv.numel() == N_tot, "scale length mismatch in qkv_prepacked_x");

    const void* bias_ptr = nullptr;
    LoRADtype bias_dt = LoRADtype::BF16;
    if (bias_opt.has_value() && bias_opt->defined()) {
        const auto& b = *bias_opt;
        TORCH_CHECK(b.is_cuda() && b.device() == x_fp16.device() && b.is_contiguous() && b.numel() == N_tot,
                    "bias must be contiguous CUDA tensor of length N_tot");
        bias_dt = parse_lora_dtype(b.scalar_type());
        bias_ptr = b.data_ptr();
    }

    c10::cuda::CUDAGuard device_guard(x_fp16.device());
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5), "requires SM 7.5 or newer");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();

    auto c_f32 = torch::empty({M64, N_tot}, x_fp16.options().dtype(at::kFloat));
    const float one = 1.0f;
    const float zero = 0.0f;
    TORCH_CHECK(
        cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(N_tot), static_cast<int>(M64), static_cast<int>(K64),
            &one,
            b_qkv_fp16.data_ptr<at::Half>(), CUDA_R_16F, static_cast<int>(K64),
            x_fp16.data_ptr<at::Half>(), CUDA_R_16F, static_cast<int>(K64),
            &zero,
            c_f32.data_ptr<float>(), CUDA_R_32F, static_cast<int>(N_tot),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
        "cublasGemmEx failed in turing_bf16_qkv_prepacked_x");

    auto bf16_opts = x_fp16.options().dtype(at::kBFloat16);
    auto out0 = torch::empty({M64, n0}, bf16_opts);
    auto out1 = torch::empty({M64, n1}, bf16_opts);
    auto out2 = torch::empty({M64, n2}, bf16_opts);

    const size_t total = static_cast<size_t>(M64) * static_cast<size_t>(N_tot);
    const size_t blocks = (total + 255) / 256;
    TORCH_CHECK(blocks <= 2147483647ULL, "qkv split epilogue grid exceeds CUDA maxGridSize.x");

    rescale_rowcol_split3_epilogue_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        c_f32.data_ptr<float>(),
        s_x.data_ptr<float>(),
        s_b_qkv.data_ptr<float>(),
        bias_ptr,
        bias_dt,
        reinterpret_cast<__nv_bfloat16*>(out0.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out1.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out2.data_ptr<at::BFloat16>()),
        M64, n0, n1, n2);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out0, out1, out2};
}

std::tuple<torch::Tensor, torch::Tensor> turing_bf16_gate_up_swiglu_pack_prepacked_x_ext(
    const torch::Tensor& x_fp16,
    const torch::Tensor& s_x,
    const torch::Tensor& b_gu_fp16,
    const torch::Tensor& s_b_gu,
    const c10::optional<torch::Tensor>& bias_opt) {

    TORCH_CHECK(x_fp16.is_cuda() && s_x.is_cuda() && b_gu_fp16.is_cuda() && s_b_gu.is_cuda(),
                "x_fp16, s_x, b_gu_fp16, and s_b_gu must be CUDA tensors");
    TORCH_CHECK(x_fp16.scalar_type() == at::kHalf && x_fp16.dim() == 2 && x_fp16.is_contiguous(),
                "x_fp16 must be 2D contiguous CUDA float16 [M, K]");
    TORCH_CHECK(b_gu_fp16.scalar_type() == at::kHalf && b_gu_fp16.dim() == 2 && b_gu_fp16.is_contiguous(),
                "b_gu_fp16 must be 2D contiguous CUDA float16 [2 * mlp, K]");
    TORCH_CHECK(s_x.scalar_type() == at::kFloat && s_x.is_contiguous() &&
                s_b_gu.scalar_type() == at::kFloat && s_b_gu.is_contiguous(),
                "s_x and s_b_gu must be contiguous CUDA float32");

    const int64_t M64 = x_fp16.size(0);
    const int64_t K64 = x_fp16.size(1);
    const int64_t N_gu = b_gu_fp16.size(0);
    TORCH_CHECK(b_gu_fp16.size(1) == K64 && (N_gu % 2) == 0 && N_gu >= 2,
                "b_gu_fp16 must have shape [2 * mlp, K]");
    const int64_t mlp64 = N_gu / 2;
    TORCH_CHECK(M64 >= 1 && M64 <= MAX_DIM && N_gu <= MAX_DIM && K64 >= 1 && K64 <= MAX_DIM,
                "M, 2*mlp, K must be within [1, 2^30]");
    TORCH_CHECK(s_x.numel() == M64 && s_b_gu.numel() == N_gu, "scale length mismatch in gate_up_swiglu_pack");

    const void* bias_ptr = nullptr;
    LoRADtype bias_dt = LoRADtype::BF16;
    if (bias_opt.has_value() && bias_opt->defined()) {
        const auto& b = *bias_opt;
        TORCH_CHECK(b.is_cuda() && b.device() == x_fp16.device() && b.is_contiguous() && b.numel() == N_gu,
                    "bias must be contiguous CUDA tensor of length 2 * mlp");
        bias_dt = parse_lora_dtype(b.scalar_type());
        bias_ptr = b.data_ptr();
    }

    c10::cuda::CUDAGuard device_guard(x_fp16.device());
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5), "requires SM 7.5 or newer");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();

    auto c_gu_f32 = torch::empty({M64, N_gu}, x_fp16.options().dtype(at::kFloat));
    const float one = 1.0f;
    const float zero = 0.0f;
    TORCH_CHECK(
        cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(N_gu), static_cast<int>(M64), static_cast<int>(K64),
            &one,
            b_gu_fp16.data_ptr<at::Half>(), CUDA_R_16F, static_cast<int>(K64),
            x_fp16.data_ptr<at::Half>(), CUDA_R_16F, static_cast<int>(K64),
            &zero,
            c_gu_f32.data_ptr<float>(), CUDA_R_32F, static_cast<int>(N_gu),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
        "cublasGemmEx failed in turing_bf16_gate_up_swiglu_pack_prepacked_x");

    auto out_fp16 = torch::empty({M64, mlp64}, x_fp16.options().dtype(at::kHalf));
    auto out_scales = torch::empty({M64}, x_fp16.options().dtype(at::kFloat));

    const float* c_ptr = c_gu_f32.data_ptr<float>();
    const float* sa_ptr = s_x.data_ptr<float>();
    const float* sb_ptr = s_b_gu.data_ptr<float>();
    half* out_ptr = reinterpret_cast<half*>(out_fp16.data_ptr<at::Half>());
    float* sout_ptr = out_scales.data_ptr<float>();

    const bool aligned8 = ((mlp64 % 8) == 0) &&
                          ((reinterpret_cast<uintptr_t>(c_ptr) % 16u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(sb_ptr) % 16u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(out_ptr) % 16u) == 0u);

    if (aligned8 && mlp64 <= 4096) {
        rescale_swiglu_rowscale_pack_reg_kernel<256, 2><<<static_cast<unsigned int>(M64), 256, 0, stream>>>(
            c_ptr, sa_ptr, sb_ptr, bias_ptr, bias_dt, out_ptr, sout_ptr, M64, mlp64);
    } else if (aligned8 && mlp64 <= 16384) {
        rescale_swiglu_rowscale_pack_reg_kernel<512, 4><<<static_cast<unsigned int>(M64), 512, 0, stream>>>(
            c_ptr, sa_ptr, sb_ptr, bias_ptr, bias_dt, out_ptr, sout_ptr, M64, mlp64);
    } else {
        rescale_swiglu_rowscale_pack_stream_kernel<<<static_cast<unsigned int>(M64), 256, 0, stream>>>(
            c_ptr, sa_ptr, sb_ptr, bias_ptr, bias_dt, out_ptr, sout_ptr, M64, mlp64);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_fp16, out_scales};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("turing_bf16_gemm", &turing_bf16_gemm, "SM 7.5 micro-scaled BF16 Tensor Core GEMM");
    m.def(
        "prepack_bf16_weight",
        &prepack_bf16_weight,
        py::arg("weight_nk"),
        py::arg("mode") = "prescaled_vec32",
        py::arg("include_bwd") = true,
        "Prepack frozen BF16 weight into lossless FP16 + 2^E scales");
    m.def("turing_bf16_gemm_prepacked_b", &turing_bf16_gemm_prepacked_b, "SM 7.5 GEMM against prepacked BF16 weight");
    m.def("turing_bf16_lora_linear_fwd", &turing_bf16_lora_linear_fwd, "SM 7.5 shared-scale BF16 Tensor Core LoRA forward");
    m.def("turing_bf16_lora_linear_bwd", &turing_bf16_lora_linear_bwd, "SM 7.5 shared-scale BF16 Tensor Core LoRA backward");
    m.def("pack_bf16_rowscale_ext", &pack_bf16_rowscale_ext, "Lossless 2^E per-row BF16 -> FP16 pack");
    m.def("fused_rmsnorm_pack_bf16_ext", &fused_rmsnorm_pack_bf16_ext, "Single-pass BF16 RMSNorm + 2^E row-shift pack");
    m.def("fused_residual_rmsnorm_pack_bf16_ext", &fused_residual_rmsnorm_pack_bf16_ext, "Single-pass BF16 Residual-Add + RMSNorm + 2^E row-shift pack");
    m.def("fused_swiglu_pack_bf16_ext", &fused_swiglu_pack_bf16_ext, "Single-pass BF16 SwiGLU + 2^E row-shift pack");
    m.def("fused_transpose_bhsd_pack_bf16_ext", &fused_transpose_bhsd_pack_bf16_ext, "Single-pass [B,H,S,D]->[B,S,H*D] transpose + 2^E row-shift pack");
    m.def("turing_bf16_linear_prepacked_x_ext", &turing_bf16_linear_prepacked_x_ext, "SM 7.5 BF16 Linear from pre-packed (x_fp16, s_x)");
    m.def("turing_bf16_qkv_prepacked_x_ext", &turing_bf16_qkv_prepacked_x_ext, "SM 7.5 fused QKV Linear from pre-packed (x_fp16, s_x)");
    m.def("turing_bf16_gate_up_swiglu_pack_prepacked_x_ext", &turing_bf16_gate_up_swiglu_pack_prepacked_x_ext, "SM 7.5 fused Gate+Up GEMM + SwiGLU + 2^E pack");
}
