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

struct alignas(16) Bf16Vec8 {
    uint16_t u[8];
};

__device__ __forceinline__ float exp2_clamped(int exp_unbiased) {
    int e = exp_unbiased < -126 ? -126 : (exp_unbiased > 126 ? 126 : exp_unbiased);
    uint32_t bits = static_cast<uint32_t>(127 + e) << 23;
    return __uint_as_float(bits);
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

    const int tile_idx = blockIdx.x * 64 + (threadIdx.x >> 2);
    const int num_k_tiles = cols_pad / BK;
    const int total_tiles = rows_pad * num_k_tiles;
    if (tile_idx >= total_tiles) {
        return;
    }
    const int row = tile_idx / num_k_tiles;
    const int kt = tile_idx % num_k_tiles;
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

    const int bn = blockIdx.x;
    const int bk = blockIdx.y;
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
                    acc[mi][nsg * 2 + ni][0] = fmaf(tmp[mi][ni][0], sa_vals[mi][0] * sb0, acc[mi][nsg * 2 + ni][0]);
                    acc[mi][nsg * 2 + ni][1] = fmaf(tmp[mi][ni][1], sa_vals[mi][0] * sb1, acc[mi][nsg * 2 + ni][1]);
                    acc[mi][nsg * 2 + ni][2] = fmaf(tmp[mi][ni][2], sa_vals[mi][1] * sb0, acc[mi][nsg * 2 + ni][2]);
                    acc[mi][nsg * 2 + ni][3] = fmaf(tmp[mi][ni][3], sa_vals[mi][1] * sb1, acc[mi][nsg * 2 + ni][3]);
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
    float v = in_f32[idx] * (__ldg(sA + r) * __ldg(sB + c));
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
                    acc[mi][ng * 4 + ni][0] = fmaf(tmp[mi][ni][0], sa_vals[mi][0] * sb0, acc[mi][ng * 4 + ni][0]);
                    acc[mi][ng * 4 + ni][1] = fmaf(tmp[mi][ni][1], sa_vals[mi][0] * sb1, acc[mi][ng * 4 + ni][1]);
                    acc[mi][ng * 4 + ni][2] = fmaf(tmp[mi][ni][2], sa_vals[mi][1] * sb0, acc[mi][ng * 4 + ni][2]);
                    acc[mi][ng * 4 + ni][3] = fmaf(tmp[mi][ni][3], sa_vals[mi][1] * sb1, acc[mi][ng * 4 + ni][3]);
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
    kernel<<<grid_m * grid_n, THREADS, smem_bytes, stream>>>(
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
        auto fp16_t = torch::empty({rows_pad, cols_pad}, mat.options().dtype(at::kHalf));
        auto scales_t = torch::empty({num_k_tiles, rows_pad}, mat.options().dtype(at::kFloat));
        int total_tiles = rows_pad * num_k_tiles;
        int blocks = (total_tiles + 63) / 64;
        bool aligned8 = ((reinterpret_cast<uintptr_t>(ptr) % 16) == 0) && ((cols % 8) == 0);
        quantize_bf16_rowmajor_k32_kernel<<<blocks, 256, 0, stream>>>(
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
        auto fp16_t = torch::empty({N_pad, K_pad}, mat.options().dtype(at::kHalf));
        auto scales_t = torch::empty({num_k_tiles, N_pad}, mat.options().dtype(at::kFloat));
        dim3 grid(N_pad / 32, num_k_tiles);
        quantize_bf16_transpose_kn_to_nk_k32_kernel<<<grid, 256, 0, stream>>>(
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
    kernel<<<grid_m * grid_n, THREADS, smem_bytes, stream>>>(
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
    kernel<<<grid_m * grid_n, THREADS, smem_bytes, stream>>>(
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

}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> prepack_bf16_weight(
    const torch::Tensor& weight_nk,
    const std::string& mode) {
    TORCH_CHECK(weight_nk.is_cuda(), "weight_nk must be a CUDA tensor");
    TORCH_CHECK(weight_nk.scalar_type() == at::kBFloat16, "weight_nk must be torch.bfloat16");
    TORCH_CHECK(weight_nk.dim() == 2 && weight_nk.is_contiguous(), "weight_nk must be 2D contiguous [N, K]");
    const int64_t N64 = weight_nk.size(0);
    const int64_t K64 = weight_nk.size(1);
    TORCH_CHECK(N64 >= 1 && N64 <= 65536 && K64 >= 1 && K64 <= 65536, "N, K must be within [1, 65536]");

    c10::cuda::CUDAGuard device_guard(weight_nk.device());
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5), "requires SM 7.5 or newer");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (mode == "prescaled_vec32") {
        auto [w_nt_fp16, s_w_nt] = quantize_matrix_k32(weight_nk, false, 128, stream);
        auto [w_nn_fp16, s_w_nn] = quantize_matrix_k32(weight_nk, true, 128, stream);
        return {w_nt_fp16, s_w_nt, w_nn_fp16, s_w_nn};
    } else if (mode == "rowcol_cublas") {
        auto [w_nt_fp16, s_w_nt] = quantize_rowscale(weight_nk, stream);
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
    const bool out_fp32 = (out_dtype == "fp32");
    TORCH_CHECK(out_fp32 || out_dtype == "bf16", "out_dtype must be 'bf16' or 'fp32'");
    c10::cuda::CUDAGuard device_guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int M = static_cast<int>(a.size(0));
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
    TORCH_CHECK(M64 >= 1 && M64 <= 65536 && N64 >= 1 && N64 <= 65536 && K64 >= 1 && K64 <= 65536,
                "M, N, K must be within [1, 65536]");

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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("turing_bf16_gemm", &turing_bf16_gemm, "SM 7.5 micro-scaled BF16 Tensor Core GEMM");
    m.def("prepack_bf16_weight", &prepack_bf16_weight, "Prepack frozen BF16 weight into lossless FP16 + 2^E scales");
    m.def("turing_bf16_gemm_prepacked_b", &turing_bf16_gemm_prepacked_b, "SM 7.5 GEMM against prepacked BF16 weight");
}
