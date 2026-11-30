// SM 7.5 (Turing) lossless register-unpack Ada FP8 (E4M3FN / E5M2) Tensor Core CUDA kernels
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
#include <cmath>
#include <string>
#include <tuple>

namespace {

constexpr int BK = 32;
constexpr int64_t MAX_DIM = 1LL << 30;

// A_MODE values
constexpr int A_FP8 = 0;
constexpr int A_FP16 = 1;
constexpr int A_BF16 = 2;

// OUT_DTYPE codes
constexpr int OUT_FP16_CODE = 0;
constexpr int OUT_BF16_CODE = 1;
constexpr int OUT_FP32_CODE = 2;

// Scale mode codes for A in block128 kernel
constexpr int A_SCALE_SCALAR = 0;
constexpr int A_SCALE_ROW = 1;
constexpr int A_SCALE_BLOCK128 = 2;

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

__device__ __forceinline__ uint4 convert_bf16_vec8_scaled(const Bf16Vec8& v, float inv_scale) {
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

// Branchless bit-exact SWAR FP8 -> FP16 register unpack on SM 7.5:
// - E5M2: exact 8-bit left shift into IEEE FP16 via PRMT (1 instruction per half2).
// - E4M3FN: PRMT + SHF.R + LOP3 + NaN carry (mag==0x7F -> 0x7F80) + HMUL2(256.0, 256.0),
//   preserving +-0.0, all 7 subnormals, all normals up to +-448.0, and quiet NaNs.
__device__ __forceinline__ uint32_t cvt_e4m3_prmt_to_h2(uint32_t u) {
    uint32_t shr = (u >> 1) & 0x3F803F80u;
    uint32_t nan_bit = (shr + 0x00800080u) & 0x40004000u;
    uint32_t pre = (u & 0x80008000u) | shr | nan_bit;
    const uint32_t kScale256 = 0x5C005C00u;
    __half2 h = __hmul2(
        *reinterpret_cast<const __half2*>(&pre),
        *reinterpret_cast<const __half2*>(&kScale256));
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ void unpack_fp8x4_to_h2x2(
    uint32_t p4, bool is_e5m2, uint32_t& h01, uint32_t& h23) {
    uint32_t u01, u23;
    asm("prmt.b32 %0, %1, 0, 0x1404;" : "=r"(u01) : "r"(p4));
    asm("prmt.b32 %0, %1, 0, 0x3424;" : "=r"(u23) : "r"(p4));
    if (is_e5m2) {
        h01 = u01;
        h23 = u23;
    } else {
        h01 = cvt_e4m3_prmt_to_h2(u01);
        h23 = cvt_e4m3_prmt_to_h2(u23);
    }
}

__device__ __forceinline__ void unpack_fp8x16_to_fp16x16(
    const uint4& raw16, bool is_e5m2, uint4& out_lo, uint4& out_hi) {
    unpack_fp8x4_to_h2x2(raw16.x, is_e5m2, out_lo.x, out_lo.y);
    unpack_fp8x4_to_h2x2(raw16.y, is_e5m2, out_lo.z, out_lo.w);
    unpack_fp8x4_to_h2x2(raw16.z, is_e5m2, out_hi.x, out_hi.y);
    unpack_fp8x4_to_h2x2(raw16.w, is_e5m2, out_hi.z, out_hi.w);
}

__device__ __forceinline__ uint16_t unpack_fp8x1_to_h1(uint8_t b, bool is_e5m2) {
    uint32_t u = static_cast<uint32_t>(b) << 8;
    if (is_e5m2) {
        return static_cast<uint16_t>(u);
    }
    return static_cast<uint16_t>(cvt_e4m3_prmt_to_h2(u) & 0xFFFFu);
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

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t (&r)[2], const half* smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r[0]), "=r"(r[1])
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

__device__ __forceinline__ uint4 load_fp8_vec16(
    const uint8_t* base, int row, int col, int max_rows, int max_cols, bool aligned16) {
    uint4 v{0u, 0u, 0u, 0u};
    if (row < max_rows) {
        const uint8_t* row_ptr = base + static_cast<size_t>(row) * max_cols + col;
        if (aligned16 && (col + 16 <= max_cols)) {
            v = *reinterpret_cast<const uint4*>(row_ptr);
        } else {
            uint8_t* dst = reinterpret_cast<uint8_t*>(&v);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                dst[i] = (col + i < max_cols) ? row_ptr[i] : 0u;
            }
        }
    }
    return v;
}

__device__ __forceinline__ Bf16Vec8 load_u16_vec8(
    const uint16_t* base, int row, int col, int max_rows, int max_cols, bool aligned8) {
    Bf16Vec8 v{};
    if (row < max_rows) {
        const uint16_t* row_ptr = base + static_cast<size_t>(row) * max_cols + col;
        if (aligned8 && (col + 8 <= max_cols)) {
            *reinterpret_cast<uint4*>(&v) = *reinterpret_cast<const uint4*>(row_ptr);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v.u[i] = (col + i < max_cols) ? row_ptr[i] : 0u;
            }
        }
    }
    return v;
}

__device__ __forceinline__ float load_scale_a_block128(
    const float* scale_a, float alpha_a, int row, int kb, int M, int num_kb, int a_scale_mode) {
    if (row >= M) {
        return 0.0f;
    }
    if (a_scale_mode == A_SCALE_SCALAR) {
        return alpha_a;
    }
    if (a_scale_mode == A_SCALE_ROW) {
        return __ldg(scale_a + row);
    }
    return __ldg(scale_a + static_cast<size_t>(row) * num_kb + kb);
}

__device__ __forceinline__ float load_scale_b_block128(
    const float* scale_b, int col, int kb, int N, int num_kb, int ceil_n128,
    bool b_is_2d_128, bool transpose_b) {
    if (col >= N) {
        return 0.0f;
    }
    int n_idx = b_is_2d_128 ? (col >> 7) : col;
    int n_dim = b_is_2d_128 ? ceil_n128 : N;
    size_t offset = transpose_b
        ? (static_cast<size_t>(n_idx) * num_kb + kb)
        : (static_cast<size_t>(kb) * n_dim + n_idx);
    return __ldg(scale_b + offset);
}

__device__ __forceinline__ void store_output_pair(
    void* C, const void* __restrict__ res_ptr,
    int out_dtype_code, int r, int c0, int M, int N, float v0, float v1) {
    if (r >= M) {
        return;
    }
    const size_t base = static_cast<size_t>(r) * N + c0;
    if (out_dtype_code == OUT_FP32_CODE) {
        float* C_f32 = static_cast<float*>(C);
        if (res_ptr != nullptr) {
            const float* R_f32 = static_cast<const float*>(res_ptr);
            if (c0 < N) v0 += R_f32[base];
            if (c0 + 1 < N) v1 += R_f32[base + 1];
        }
        if ((N & 1) == 0 && c0 + 1 < N) {
            *reinterpret_cast<float2*>(C_f32 + base) = make_float2(v0, v1);
        } else {
            if (c0 < N) C_f32[base] = v0;
            if (c0 + 1 < N) C_f32[base + 1] = v1;
        }
    } else if (out_dtype_code == OUT_BF16_CODE) {
        __nv_bfloat16* C_bf16 = static_cast<__nv_bfloat16*>(C);
        if (res_ptr != nullptr) {
            const uint16_t* R_bf16 = static_cast<const uint16_t*>(res_ptr);
            if (c0 < N) {
                __nv_bfloat16 b0 = __float2bfloat16_rn(v0);
                v0 = bf16_bits_to_f32(*reinterpret_cast<uint16_t*>(&b0)) + bf16_bits_to_f32(R_bf16[base]);
            }
            if (c0 + 1 < N) {
                __nv_bfloat16 b1 = __float2bfloat16_rn(v1);
                v1 = bf16_bits_to_f32(*reinterpret_cast<uint16_t*>(&b1)) + bf16_bits_to_f32(R_bf16[base + 1]);
            }
        }
        if ((N & 1) == 0 && c0 + 1 < N) {
            *reinterpret_cast<__nv_bfloat162*>(C_bf16 + base) = __floats2bfloat162_rn(v0, v1);
        } else {
            if (c0 < N) C_bf16[base] = __float2bfloat16_rn(v0);
            if (c0 + 1 < N) C_bf16[base + 1] = __float2bfloat16_rn(v1);
        }
    } else {
        half* C_fp16 = static_cast<half*>(C);
        if (res_ptr != nullptr) {
            const half* R_fp16 = static_cast<const half*>(res_ptr);
            if (c0 < N) v0 = __half2float(__float2half_rn(v0)) + __half2float(R_fp16[base]);
            if (c0 + 1 < N) v1 = __half2float(__float2half_rn(v1)) + __half2float(R_fp16[base + 1]);
        }
        if ((N & 1) == 0 && c0 + 1 < N) {
            *reinterpret_cast<__half2*>(C_fp16 + base) = __floats2half2_rn(v0, v1);
        } else {
            if (c0 < N) C_fp16[base] = __float2half_rn(v0);
            if (c0 + 1 < N) C_fp16[base + 1] = __float2half_rn(v1);
        }
    }
}

template <
    int BM, int BN, int WM, int WN, int THREADS, int MIN_BLOCKS,
    int A_MODE, bool TRANSPOSE_B, bool BLOCK128_SCALE>
__global__ __launch_bounds__(THREADS, MIN_BLOCKS) void sm75_fp8_tc_kernel(
    const void* __restrict__ A_raw,
    const uint8_t* __restrict__ B_u8,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    const float* __restrict__ bias_f32,
    void* __restrict__ C_or_workspace,
    int M, int N, int K,
    int grid_m, int grid_n,
    int kt_per_split,
    float alpha_a, float alpha_b,
    int a_scale_mode,
    bool b_is_2d_128,
    bool is_a_e5m2,
    bool is_b_e5m2,
    bool aligned_a,
    bool aligned_b,
    int out_dtype_code,
    const void* __restrict__ res_ptr = nullptr) {

    constexpr int WARPS_M = BM / WM;
    constexpr int WARPS_N = BN / WN;
    static_assert(WARPS_M * WARPS_N == THREADS / 32, "Warp decomposition must cover full CTA tile");
    constexpr int M_TILES = WM / 16;
    constexpr int N_SUB16 = WN / 16;
    constexpr bool NEEDS_STEP_SCALE = BLOCK128_SCALE || (A_MODE == A_BF16);

    constexpr int A_FP8_ROWS_PER_PASS = THREADS / 2;
    constexpr int A_FP8_PASSES = (BM + A_FP8_ROWS_PER_PASS - 1) / A_FP8_ROWS_PER_PASS;
    constexpr int A16_ROWS_PER_PASS = THREADS / 4;
    constexpr int A16_PASSES = (BM + A16_ROWS_PER_PASS - 1) / A16_ROWS_PER_PASS;
    constexpr int A_PASSES = (A_MODE == A_FP8) ? A_FP8_PASSES : A16_PASSES;

    constexpr int B_ACTIVE_BYTES = BN * BK;
    constexpr int B_PASSES = (B_ACTIVE_BYTES + THREADS * 16 - 1) / (THREADS * 16);
    static_assert(B_PASSES >= 1, "B_PASSES must be >= 1");
    constexpr int B_NT_ROWS_PER_PASS = THREADS / 2;
    constexpr int B_NN_TPK = BN / 16;
    constexpr int B_NN_KPP = THREADS / B_NN_TPK;

    extern __shared__ char smem_raw[];
    half* smem_A = reinterpret_cast<half*>(smem_raw);
    half* smem_B = smem_A + 2 * BM * BK;
    float* smem_sA_bf16 = reinterpret_cast<float*>(smem_B + 2 * BN * BK);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id / WARPS_N) * WM;
    const int warp_n = (warp_id % WARPS_N) * WN;

    const int pid = blockIdx.x;
    const int split_id = blockIdx.y;
    const int split_k = gridDim.y;

    constexpr int GROUP_M = 8;
    const int num_pid_in_group = GROUP_M * grid_n;
    const int group_id_cta = pid / num_pid_in_group;
    const int first_pid_m = group_id_cta * GROUP_M;
    const int group_size_m = min(grid_m - first_pid_m, GROUP_M);
    const int cta_m = (first_pid_m + (pid % group_size_m)) * BM;
    const int cta_n = ((pid % num_pid_in_group) / group_size_m) * BN;

    float acc[M_TILES][N_SUB16 * 2][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N_SUB16 * 2; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const int num_k_tiles = (K + BK - 1) / BK;
    const int kt_start = split_id * kt_per_split;
    const int kt_end = min(num_k_tiles, kt_start + kt_per_split);

    uint4 ldg_a_u4[A_PASSES];
    Bf16Vec8 ldg_a_bf16[A_PASSES];
    uint4 ldg_b_u4[B_PASSES];

    auto issue_loads = [&](int k_base) {
        if constexpr (A_MODE == A_FP8) {
            const uint8_t* A_u8 = static_cast<const uint8_t*>(A_raw);
            const int col_a = (tid & 1) * 16;
            #pragma unroll
            for (int p = 0; p < A_PASSES; ++p) {
                int row_a = p * A_FP8_ROWS_PER_PASS + (tid >> 1);
                if (BM >= A_FP8_ROWS_PER_PASS || row_a < BM) {
                    ldg_a_u4[p] = load_fp8_vec16(A_u8, cta_m + row_a, k_base + col_a, M, K, aligned_a);
                }
            }
        } else {
            const uint16_t* A_u16 = static_cast<const uint16_t*>(A_raw);
            const int col_a = (tid & 3) * 8;
            #pragma unroll
            for (int p = 0; p < A_PASSES; ++p) {
                int row_a = p * A16_ROWS_PER_PASS + (tid >> 2);
                if (BM >= A16_ROWS_PER_PASS || row_a < BM) {
                    ldg_a_bf16[p] = load_u16_vec8(A_u16, cta_m + row_a, k_base + col_a, M, K, aligned_a);
                }
            }
        }

        if constexpr (TRANSPOSE_B) {
            const int col_b = (tid & 1) * 16;
            #pragma unroll
            for (int p = 0; p < B_PASSES; ++p) {
                int row_b = p * B_NT_ROWS_PER_PASS + (tid >> 1);
                if (BN >= B_NT_ROWS_PER_PASS || row_b < BN) {
                    ldg_b_u4[p] = load_fp8_vec16(B_u8, cta_n + row_b, k_base + col_b, N, K, aligned_b);
                }
            }
        } else {
            const int col_n = (tid % B_NN_TPK) * 16;
            #pragma unroll
            for (int p = 0; p < B_PASSES; ++p) {
                int row_k = p * B_NN_KPP + (tid / B_NN_TPK);
                if (BK >= B_NN_KPP || row_k < BK) {
                    ldg_b_u4[p] = load_fp8_vec16(B_u8, k_base + row_k, cta_n + col_n, K, N, aligned_b);
                }
            }
        }
    };

    auto commit_stage = [&](int stage) {
        half* sA_ptr = smem_A + stage * BM * BK;
        half* sB_ptr = smem_B + stage * BN * BK;

        if constexpr (A_MODE == A_FP8) {
            const int col_a = (tid & 1) * 16;
            #pragma unroll
            for (int p = 0; p < A_PASSES; ++p) {
                int row_a = p * A_FP8_ROWS_PER_PASS + (tid >> 1);
                if (BM >= A_FP8_ROWS_PER_PASS || row_a < BM) {
                    uint4 lo, hi;
                    unpack_fp8x16_to_fp16x16(ldg_a_u4[p], is_a_e5m2, lo, hi);
                    *reinterpret_cast<uint4*>(sA_ptr + swiz32_offset(row_a, col_a)) = lo;
                    *reinterpret_cast<uint4*>(sA_ptr + swiz32_offset(row_a, col_a + 8)) = hi;
                }
            }
        } else if constexpr (A_MODE == A_FP16) {
            const int col_a = (tid & 3) * 8;
            #pragma unroll
            for (int p = 0; p < A_PASSES; ++p) {
                int row_a = p * A16_ROWS_PER_PASS + (tid >> 2);
                if (BM >= A16_ROWS_PER_PASS || row_a < BM) {
                    *reinterpret_cast<uint4*>(sA_ptr + swiz32_offset(row_a, col_a)) =
                        *reinterpret_cast<const uint4*>(&ldg_a_bf16[p]);
                }
            }
        } else {
            float* scA_ptr = smem_sA_bf16 + stage * BM;
            const int col_a = (tid & 3) * 8;
            #pragma unroll
            for (int p = 0; p < A_PASSES; ++p) {
                int row_a = p * A16_ROWS_PER_PASS + (tid >> 2);
                if (BM >= A16_ROWS_PER_PASS || row_a < BM) {
                    uint16_t m = vec8_max_abs(ldg_a_bf16[p]);
                    m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
                    m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
                    int shift = compute_vec_shift(m);
                    float inv_s = exp2_clamped(-shift);
                    uint4 packed = convert_bf16_vec8_scaled(ldg_a_bf16[p], inv_s);
                    *reinterpret_cast<uint4*>(sA_ptr + swiz32_offset(row_a, col_a)) = packed;
                    if ((tid & 3) == 0) {
                        scA_ptr[row_a] = (m == 0) ? 0.0f : exp2_clamped(shift);
                    }
                }
            }
        }

        if constexpr (TRANSPOSE_B) {
            const int col_b = (tid & 1) * 16;
            #pragma unroll
            for (int p = 0; p < B_PASSES; ++p) {
                int row_b = p * B_NT_ROWS_PER_PASS + (tid >> 1);
                if (BN >= B_NT_ROWS_PER_PASS || row_b < BN) {
                    uint4 lo, hi;
                    unpack_fp8x16_to_fp16x16(ldg_b_u4[p], is_b_e5m2, lo, hi);
                    *reinterpret_cast<uint4*>(sB_ptr + swiz32_offset(row_b, col_b)) = lo;
                    *reinterpret_cast<uint4*>(sB_ptr + swiz32_offset(row_b, col_b + 8)) = hi;
                }
            }
        } else {
            const int col_n = (tid % B_NN_TPK) * 16;
            #pragma unroll
            for (int p = 0; p < B_PASSES; ++p) {
                int row_k = p * B_NN_KPP + (tid / B_NN_TPK);
                if (BK >= B_NN_KPP || row_k < BK) {
                    uint4 lo, hi;
                    unpack_fp8x16_to_fp16x16(ldg_b_u4[p], is_b_e5m2, lo, hi);
                    *reinterpret_cast<uint4*>(sB_ptr + swiz_kn_offset<BN>(row_k, col_n)) = lo;
                    *reinterpret_cast<uint4*>(sB_ptr + swiz_kn_offset<BN>(row_k, col_n + 8)) = hi;
                }
            }
        }
    };

    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int lane16 = lane & 15;
    const int num_kb = (K + 127) >> 7;
    const int ceil_n128 = (N + 127) >> 7;

    if (kt_start < kt_end) {
        issue_loads(kt_start * BK);
        commit_stage(0);
        __syncthreads();

        float sa_blk[M_TILES][2];
        float sb_blk[N_SUB16][2][2];

        for (int kt = kt_start; kt < kt_end; ++kt) {
            const int cur_stage = (kt - kt_start) & 1;
            if (kt + 1 < kt_end) {
                issue_loads((kt + 1) * BK);
            }

            const half* sA_cur = smem_A + cur_stage * BM * BK;
            const half* sB_cur = smem_B + cur_stage * BN * BK;

            if constexpr (!NEEDS_STEP_SCALE) {
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint32_t a_frag[M_TILES][2];
                    if constexpr (M_TILES == 1) {
                        ldmatrix_x2(a_frag[0], sA_cur + swiz32_offset(warp_m + lane16, kk * 8));
                    } else {
                        #pragma unroll
                        for (int mg = 0; mg < M_TILES / 2; ++mg) {
                            uint32_t r[4];
                            ldmatrix_x4(r, sA_cur + swiz32_offset(warp_m + mg * 32 + lane, kk * 8));
                            a_frag[mg * 2 + 0][0] = r[0];
                            a_frag[mg * 2 + 0][1] = r[1];
                            a_frag[mg * 2 + 1][0] = r[2];
                            a_frag[mg * 2 + 1][1] = r[3];
                        }
                    }

                    #pragma unroll
                    for (int nsg = 0; nsg < N_SUB16; ++nsg) {
                        uint32_t b_frag[2];
                        if constexpr (TRANSPOSE_B) {
                            ldmatrix_x2(b_frag, sB_cur + swiz32_offset(warp_n + nsg * 16 + lane16, kk * 8));
                        } else {
                            int sub_m = lane16 >> 3;
                            int sub_k = lane16 & 7;
                            ldmatrix_x2_trans(
                                b_frag,
                                sB_cur + swiz_kn_offset<BN>(kk * 8 + sub_k, warp_n + nsg * 16 + sub_m * 8));
                        }
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi) {
                            #pragma unroll
                            for (int ni = 0; ni < 2; ++ni) {
                                mma_m16n8k8_f32(
                                    acc[mi][nsg * 2 + ni],
                                    a_frag[mi][0], a_frag[mi][1],
                                    b_frag[ni],
                                    acc[mi][nsg * 2 + ni]);
                            }
                        }
                    }
                }
            } else {
                if constexpr (BLOCK128_SCALE) {
                    if (((kt - kt_start) & 3) == 0 || (kt & 3) == 0) {
                        const int kb = kt >> 2;
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi) {
                            int r0 = cta_m + warp_m + mi * 16 + group_id;
                            sa_blk[mi][0] = load_scale_a_block128(scale_a, alpha_a, r0, kb, M, num_kb, a_scale_mode);
                            sa_blk[mi][1] = load_scale_a_block128(scale_a, alpha_a, r0 + 8, kb, M, num_kb, a_scale_mode);
                        }
                        #pragma unroll
                        for (int nsg = 0; nsg < N_SUB16; ++nsg) {
                            #pragma unroll
                            for (int ni = 0; ni < 2; ++ni) {
                                int c0 = cta_n + warp_n + nsg * 16 + ni * 8 + tid_in_grp * 2;
                                sb_blk[nsg][ni][0] = load_scale_b_block128(
                                    scale_b, c0, kb, N, num_kb, ceil_n128, b_is_2d_128, TRANSPOSE_B);
                                sb_blk[nsg][ni][1] = load_scale_b_block128(
                                    scale_b, c0 + 1, kb, N, num_kb, ceil_n128, b_is_2d_128, TRANSPOSE_B);
                            }
                        }
                    }
                }

                float sa_step[M_TILES][2];
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    if constexpr (A_MODE == A_BF16 && BLOCK128_SCALE) {
                        const float* scA_cur = smem_sA_bf16 + cur_stage * BM;
                        sa_step[mi][0] = scA_cur[warp_m + mi * 16 + group_id] * sa_blk[mi][0];
                        sa_step[mi][1] = scA_cur[warp_m + mi * 16 + group_id + 8] * sa_blk[mi][1];
                    } else if constexpr (A_MODE == A_BF16) {
                        const float* scA_cur = smem_sA_bf16 + cur_stage * BM;
                        sa_step[mi][0] = scA_cur[warp_m + mi * 16 + group_id];
                        sa_step[mi][1] = scA_cur[warp_m + mi * 16 + group_id + 8];
                    } else {
                        sa_step[mi][0] = sa_blk[mi][0];
                        sa_step[mi][1] = sa_blk[mi][1];
                    }
                }

                #pragma unroll
                for (int nsg = 0; nsg < N_SUB16; ++nsg) {
                    float tmp[M_TILES][2][4];
                    #pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        uint32_t a_frag[M_TILES][2];
                        if constexpr (M_TILES == 1) {
                            ldmatrix_x2(a_frag[0], sA_cur + swiz32_offset(warp_m + lane16, kk * 8));
                        } else {
                            #pragma unroll
                            for (int mg = 0; mg < M_TILES / 2; ++mg) {
                                uint32_t r[4];
                                ldmatrix_x4(r, sA_cur + swiz32_offset(warp_m + mg * 32 + lane, kk * 8));
                                a_frag[mg * 2 + 0][0] = r[0];
                                a_frag[mg * 2 + 0][1] = r[1];
                                a_frag[mg * 2 + 1][0] = r[2];
                                a_frag[mg * 2 + 1][1] = r[3];
                            }
                        }

                        uint32_t b_frag[2];
                        if constexpr (TRANSPOSE_B) {
                            ldmatrix_x2(b_frag, sB_cur + swiz32_offset(warp_n + nsg * 16 + lane16, kk * 8));
                        } else {
                            int sub_m = lane16 >> 3;
                            int sub_k = lane16 & 7;
                            ldmatrix_x2_trans(
                                b_frag,
                                sB_cur + swiz_kn_offset<BN>(kk * 8 + sub_k, warp_n + nsg * 16 + sub_m * 8));
                        }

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
                        float sb0 = 1.0f;
                        float sb1 = 1.0f;
                        if constexpr (BLOCK128_SCALE) {
                            sb0 = sb_blk[nsg][ni][0];
                            sb1 = sb_blk[nsg][ni][1];
                        }
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi) {
                            acc[mi][nsg * 2 + ni][0] = fmaf(tmp[mi][ni][0], sa_step[mi][0] * sb0, acc[mi][nsg * 2 + ni][0]);
                            acc[mi][nsg * 2 + ni][1] = fmaf(tmp[mi][ni][1], sa_step[mi][0] * sb1, acc[mi][nsg * 2 + ni][1]);
                            acc[mi][nsg * 2 + ni][2] = fmaf(tmp[mi][ni][2], sa_step[mi][1] * sb0, acc[mi][nsg * 2 + ni][2]);
                            acc[mi][nsg * 2 + ni][3] = fmaf(tmp[mi][ni][3], sa_step[mi][1] * sb1, acc[mi][nsg * 2 + ni][3]);
                        }
                    }
                }
            }

            if (kt + 1 < kt_end) {
                commit_stage(cur_stage ^ 1);
                __syncthreads();
            }
        }
    }

    if (split_k > 1) {
        float* ws = static_cast<float*>(C_or_workspace) + static_cast<size_t>(split_id) * M * N;
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            int out_r0 = cta_m + warp_m + mi * 16 + group_id;
            int out_r1 = out_r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < N_SUB16 * 2; ++ni) {
                int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
                store_output_pair(ws, nullptr, OUT_FP32_CODE, out_r0, out_c0, M, N, acc[mi][ni][0], acc[mi][ni][1]);
                store_output_pair(ws, nullptr, OUT_FP32_CODE, out_r1, out_c0, M, N, acc[mi][ni][2], acc[mi][ni][3]);
            }
        }
        return;
    }

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        int out_r0 = cta_m + warp_m + mi * 16 + group_id;
        int out_r1 = out_r0 + 8;
        float sa0 = 1.0f;
        float sa1 = 1.0f;
        if constexpr (!BLOCK128_SCALE) {
            sa0 = (scale_a != nullptr) ? ((out_r0 < M) ? __ldg(scale_a + out_r0) : 0.0f) : alpha_a;
            sa1 = (scale_a != nullptr) ? ((out_r1 < M) ? __ldg(scale_a + out_r1) : 0.0f) : alpha_a;
        }
        #pragma unroll
        for (int ni = 0; ni < N_SUB16 * 2; ++ni) {
            int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
            float sb0 = 1.0f;
            float sb1 = 1.0f;
            if constexpr (!BLOCK128_SCALE) {
                sb0 = (scale_b != nullptr) ? ((out_c0 < N) ? __ldg(scale_b + out_c0) : 0.0f) : alpha_b;
                sb1 = (scale_b != nullptr) ? ((out_c0 + 1 < N) ? __ldg(scale_b + out_c0 + 1) : 0.0f) : alpha_b;
            }
            float b0 = (bias_f32 != nullptr && out_c0 < N) ? __ldg(bias_f32 + out_c0) : 0.0f;
            float b1 = (bias_f32 != nullptr && out_c0 + 1 < N) ? __ldg(bias_f32 + out_c0 + 1) : 0.0f;

            float v0 = fmaf(acc[mi][ni][0], sa0 * sb0, b0);
            float v1 = fmaf(acc[mi][ni][1], sa0 * sb1, b1);
            float v2 = fmaf(acc[mi][ni][2], sa1 * sb0, b0);
            float v3 = fmaf(acc[mi][ni][3], sa1 * sb1, b1);

            store_output_pair(C_or_workspace, res_ptr, out_dtype_code, out_r0, out_c0, M, N, v0, v1);
            store_output_pair(C_or_workspace, res_ptr, out_dtype_code, out_r1, out_c0, M, N, v2, v3);
        }
    }
}

__global__ __launch_bounds__(256) void reduce_splitk_epilogue_kernel(
    const float* __restrict__ ws_f32,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    const float* __restrict__ bias_f32,
    void* __restrict__ out_c,
    int M, int N, int split_k,
    float alpha_a, float alpha_b,
    bool apply_outer_scale,
    int out_dtype_code,
    const void* __restrict__ res_ptr = nullptr) {

    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * N;
    if (idx >= total) {
        return;
    }
    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        sum += ws_f32[static_cast<size_t>(s) * total + idx];
    }
    const int r = static_cast<int>(idx / N);
    const int c = static_cast<int>(idx % N);
    if (apply_outer_scale) {
        float sa = (scale_a != nullptr) ? __ldg(scale_a + r) : alpha_a;
        float sb = (scale_b != nullptr) ? __ldg(scale_b + c) : alpha_b;
        sum *= (sa * sb);
    }
    if (bias_f32 != nullptr) {
        sum += __ldg(bias_f32 + c);
    }
    if (out_dtype_code == OUT_FP32_CODE) {
        if (res_ptr != nullptr) sum += static_cast<const float*>(res_ptr)[idx];
        static_cast<float*>(out_c)[idx] = sum;
    } else if (out_dtype_code == OUT_BF16_CODE) {
        if (res_ptr != nullptr) {
            __nv_bfloat16 b = __float2bfloat16_rn(sum);
            sum = bf16_bits_to_f32(*reinterpret_cast<uint16_t*>(&b)) +
                  bf16_bits_to_f32(static_cast<const uint16_t*>(res_ptr)[idx]);
        }
        static_cast<__nv_bfloat16*>(out_c)[idx] = __float2bfloat16_rn(sum);
    } else {
        if (res_ptr != nullptr) {
            sum = __half2float(__float2half_rn(sum)) +
                  __half2float(static_cast<const half*>(res_ptr)[idx]);
        }
        static_cast<half*>(out_c)[idx] = __float2half_rn(sum);
    }
}

// Fast vectorized SWAR unpack kernel for the cuBLAS comparison path
__global__ __launch_bounds__(256) void unpack_fp8_to_fp16_kernel(
    const uint8_t* __restrict__ in_fp8,
    half* __restrict__ out_fp16,
    size_t numel,
    bool is_e5m2,
    bool aligned16) {

    const size_t vec_idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t base = vec_idx * 16;
    if (base >= numel) {
        return;
    }
    if (aligned16 && base + 16 <= numel) {
        uint4 raw16 = *reinterpret_cast<const uint4*>(in_fp8 + base);
        uint4 lo, hi;
        unpack_fp8x16_to_fp16x16(raw16, is_e5m2, lo, hi);
        *reinterpret_cast<uint4*>(out_fp16 + base) = lo;
        *reinterpret_cast<uint4*>(out_fp16 + base + 8) = hi;
    } else {
        uint16_t* dst = reinterpret_cast<uint16_t*>(out_fp16);
        for (size_t i = base; i < min(base + 16, numel); ++i) {
            dst[i] = unpack_fp8x1_to_h1(in_fp8[i], is_e5m2);
        }
    }
}

// Exact 2^E per-row BF16 -> FP16 micro-scaling for W8A16-BF16 fused_rowscale and cuBLAS modes
__global__ __launch_bounds__(256) void quantize_bf16_rowscale_kernel(
    const uint16_t* __restrict__ in_bf16,
    half* __restrict__ out_fp16,
    float* __restrict__ row_scales,
    int64_t rows, int64_t cols, bool aligned8,
    const float* __restrict__ extra_row_scale = nullptr,
    float extra_alpha = 1.0f) {

    __shared__ uint16_t warp_max[8];
    __shared__ float s_inv;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int tid = threadIdx.x;
    const uint16_t* r_in = in_bf16 + row * cols;
    half* r_out = out_fp16 + row * cols;

    uint16_t m = 0;
    if (aligned8) {
        for (int64_t c = static_cast<int64_t>(tid) * 8; c < cols; c += 256 * 8) {
            Bf16Vec8 v = *reinterpret_cast<const Bf16Vec8*>(r_in + c);
            m = max(m, vec8_max_abs(v));
        }
    } else {
        for (int64_t c = tid; c < cols; c += 256) {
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
        float base_s = (gm == 0) ? 0.0f : exp2_clamped(shift);
        float ext_s = (extra_row_scale != nullptr) ? __ldg(extra_row_scale + row) : extra_alpha;
        row_scales[row] = base_s * ext_s;
        s_inv = exp2_clamped(-shift);
    }
    __syncthreads();
    float inv_s = s_inv;
    if (aligned8) {
        for (int64_t c = static_cast<int64_t>(tid) * 8; c < cols; c += 256 * 8) {
            Bf16Vec8 v = *reinterpret_cast<const Bf16Vec8*>(r_in + c);
            *reinterpret_cast<uint4*>(r_out + c) = convert_bf16_vec8_scaled(v, inv_s);
        }
    } else {
        for (int64_t c = tid; c < cols; c += 256) {
            r_out[c] = __float2half_rn(bf16_bits_to_f32(r_in[c]) * inv_s);
        }
    }
}

// Block-128 dequant + exact 2^E row/col normalization for the cuBLAS block-128 comparison baseline
__global__ __launch_bounds__(256) void unpack_fp8_block128_rowscale_kernel(
    const uint8_t* __restrict__ in_fp8,
    const float* __restrict__ block_scales,
    half* __restrict__ out_fp16,
    float* __restrict__ row_exp_scales,
    int rows, int cols, int num_kb,
    float alpha_scalar,
    int scale_mode, // 0=scalar, 1=row[rows], 2=row_kb[rows, num_kb], 3=block2d[ceil(rows/128), num_kb]
    bool is_e5m2) {

    __shared__ float warp_max[8];
    __shared__ float s_inv;
    const int r = blockIdx.x;
    if (r >= rows) {
        return;
    }
    const int tid = threadIdx.x;
    const uint8_t* r_in = in_fp8 + static_cast<size_t>(r) * cols;
    half* r_out = out_fp16 + static_cast<size_t>(r) * cols;

    float max_abs = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        uint16_t hbits = unpack_fp8x1_to_h1(r_in[c], is_e5m2);
        float val = __half2float(*reinterpret_cast<const half*>(&hbits));
        float sc = alpha_scalar;
        if (scale_mode == 1) {
            sc = __ldg(block_scales + r);
        } else if (scale_mode == 2) {
            sc = __ldg(block_scales + static_cast<size_t>(r) * num_kb + (c >> 7));
        } else if (scale_mode == 3) {
            sc = __ldg(block_scales + static_cast<size_t>(r >> 7) * num_kb + (c >> 7));
        }
        max_abs = fmaxf(max_abs, fabsf(val * sc));
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, mask));
    }
    if ((tid & 31) == 0) {
        warp_max[tid >> 5] = max_abs;
    }
    __syncthreads();
    if (tid == 0) {
        float gm = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            gm = fmaxf(gm, warp_max[w]);
        }
        if (gm == 0.0f || !isfinite(gm)) {
            row_exp_scales[r] = (gm == 0.0f) ? 0.0f : 1.0f;
            s_inv = 1.0f;
        } else {
            int exp_i = 0;
            frexpf(gm, &exp_i);
            int shift = (exp_i - 1) - 14;
            shift = shift < -126 ? -126 : (shift > 113 ? 113 : shift);
            row_exp_scales[r] = exp2_clamped(shift);
            s_inv = exp2_clamped(-shift);
        }
    }
    __syncthreads();
    float inv_s = s_inv;
    for (int c = tid; c < cols; c += 256) {
        uint16_t hbits = unpack_fp8x1_to_h1(r_in[c], is_e5m2);
        float val = __half2float(*reinterpret_cast<const half*>(&hbits));
        float sc = alpha_scalar;
        if (scale_mode == 1) {
            sc = __ldg(block_scales + r);
        } else if (scale_mode == 2) {
            sc = __ldg(block_scales + static_cast<size_t>(r) * num_kb + (c >> 7));
        } else if (scale_mode == 3) {
            sc = __ldg(block_scales + static_cast<size_t>(r >> 7) * num_kb + (c >> 7));
        }
        r_out[c] = __float2half_rn((val * sc) * inv_s);
    }
}

__device__ __forceinline__ uint16_t fp8_f32_to_bf16_bits(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<uint16_t*>(&b);
}

__device__ __forceinline__ float fp8_round_f32_via_bf16(float v) {
    return bf16_bits_to_f32(fp8_f32_to_bf16_bits(v));
}

__device__ __forceinline__ Bf16Vec8 fp8_pack_f32x8_to_bf16(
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

__device__ __forceinline__ float fp8_silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__global__ __launch_bounds__(256) void epilogue_scale_bias_cast_kernel(
    const float* __restrict__ in_f32,
    const float* __restrict__ row_s1,
    const float* __restrict__ row_s2,
    const float* __restrict__ col_s,
    const float* __restrict__ bias_f32,
    void* __restrict__ out_c,
    int M, int N,
    float scalar_prod,
    int out_dtype_code,
    const void* __restrict__ res_ptr = nullptr) {

    const size_t n_sz = static_cast<size_t>(N);
    if ((N & 1) == 0) {
        const size_t pair_idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
        const size_t total_pairs = (static_cast<size_t>(M) * n_sz) >> 1;
        if (pair_idx >= total_pairs) return;
        const size_t idx0 = pair_idx << 1;
        const size_t r = idx0 / n_sz;
        const size_t c0 = idx0 % n_sz;
        float rs = scalar_prod;
        if (row_s1 != nullptr) rs *= __ldg(row_s1 + r);
        if (row_s2 != nullptr) rs *= __ldg(row_s2 + r);
        const float cs0 = (col_s != nullptr) ? __ldg(col_s + c0) : 1.0f;
        const float cs1 = (col_s != nullptr) ? __ldg(col_s + c0 + 1) : 1.0f;
        const float2 raw2 = *reinterpret_cast<const float2*>(in_f32 + idx0);
        float v0 = raw2.x * (rs * cs0);
        float v1 = raw2.y * (rs * cs1);
        if (bias_f32 != nullptr) {
            v0 += __ldg(bias_f32 + c0);
            v1 += __ldg(bias_f32 + c0 + 1);
        }
        if (out_dtype_code == OUT_FP32_CODE) {
            if (res_ptr != nullptr) {
                const float* rf = static_cast<const float*>(res_ptr);
                v0 += rf[idx0];
                v1 += rf[idx0 + 1];
            }
            *reinterpret_cast<float2*>(static_cast<float*>(out_c) + idx0) = make_float2(v0, v1);
        } else if (out_dtype_code == OUT_BF16_CODE) {
            if (res_ptr == nullptr) {
                *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(out_c) + idx0) =
                    __floats2bfloat162_rn(v0, v1);
            } else {
                const uint16_t* rb = static_cast<const uint16_t*>(res_ptr);
                float o0 = fp8_round_f32_via_bf16(v0) + bf16_bits_to_f32(rb[idx0]);
                float o1 = fp8_round_f32_via_bf16(v1) + bf16_bits_to_f32(rb[idx0 + 1]);
                *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(out_c) + idx0) =
                    __floats2bfloat162_rn(o0, o1);
            }
        } else {
            if (res_ptr == nullptr) {
                *reinterpret_cast<__half2*>(static_cast<half*>(out_c) + idx0) = __floats2half2_rn(v0, v1);
            } else {
                const half* rh = static_cast<const half*>(res_ptr);
                float o0 = __half2float(__float2half_rn(v0)) + __half2float(rh[idx0]);
                float o1 = __half2float(__float2half_rn(v1)) + __half2float(rh[idx0 + 1]);
                *reinterpret_cast<__half2*>(static_cast<half*>(out_c) + idx0) = __floats2half2_rn(o0, o1);
            }
        }
    } else {
        const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
        const size_t total = static_cast<size_t>(M) * n_sz;
        if (idx >= total) {
            return;
        }
        const size_t r = idx / n_sz;
        const size_t c = idx % n_sz;
        float s = scalar_prod;
        if (row_s1 != nullptr) s *= __ldg(row_s1 + r);
        if (row_s2 != nullptr) s *= __ldg(row_s2 + r);
        if (col_s != nullptr) s *= __ldg(col_s + c);
        float v = in_f32[idx] * s;
        if (bias_f32 != nullptr) {
            v += __ldg(bias_f32 + c);
        }
        if (out_dtype_code == OUT_FP32_CODE) {
            if (res_ptr != nullptr) v += static_cast<const float*>(res_ptr)[idx];
            static_cast<float*>(out_c)[idx] = v;
        } else if (out_dtype_code == OUT_BF16_CODE) {
            if (res_ptr != nullptr) {
                v = fp8_round_f32_via_bf16(v) + bf16_bits_to_f32(static_cast<const uint16_t*>(res_ptr)[idx]);
            }
            static_cast<__nv_bfloat16*>(out_c)[idx] = __float2bfloat16_rn(v);
        } else {
            if (res_ptr != nullptr) {
                v = __half2float(__float2half_rn(v)) + __half2float(static_cast<const half*>(res_ptr)[idx]);
            }
            static_cast<half*>(out_c)[idx] = __float2half_rn(v);
        }
    }
}

__global__ __launch_bounds__(256) void epilogue_split3_scale_bias_bf16_kernel(
    const float* __restrict__ in_f32,
    const float* __restrict__ row_s,
    const float* __restrict__ col_s,
    const float* __restrict__ bias_f32,
    __nv_bfloat16* __restrict__ out0,
    __nv_bfloat16* __restrict__ out1,
    __nv_bfloat16* __restrict__ out2,
    int64_t M,
    int64_t N0,
    int64_t N1,
    int64_t N2,
    float scalar_prod) {

    const int64_t N_tot = N0 + N1 + N2;
    const size_t n_sz = static_cast<size_t>(N_tot);
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * n_sz;
    if (idx >= total) return;

    const size_t r = idx / n_sz;
    const size_t c = idx % n_sz;
    float s = scalar_prod;
    if (row_s != nullptr) s *= __ldg(row_s + r);
    if (col_s != nullptr) s *= __ldg(col_s + c);
    float v = in_f32[idx] * s;
    if (bias_f32 != nullptr) v += __ldg(bias_f32 + c);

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
__global__ __launch_bounds__(THREADS) void fp8_rescale_swiglu_rowscale_pack_reg_kernel(
    const float* __restrict__ in_gu_f32,
    const float* __restrict__ row_s,
    const float* __restrict__ col_s_gu,
    const float* __restrict__ bias_f32,
    half* __restrict__ out_fp16,
    float* __restrict__ out_scales,
    int64_t rows,
    int64_t mlp,
    float scalar_prod) {

    constexpr int NUM_WARPS = THREADS / 32;
    __shared__ uint16_t warp_max[NUM_WARPS];
    __shared__ float s_inv;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;

    const float rs = scalar_prod * ((row_s != nullptr) ? __ldg(row_s + row) : 1.0f);
    const float* r_gate = in_gu_f32 + row * (2 * mlp);
    const float* r_up = r_gate + mlp;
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

            float gf[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
            float uf[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};

            if (col_s_gu != nullptr) {
                const float4 sg0 = __ldg(reinterpret_cast<const float4*>(col_s_gu + c));
                const float4 sg1 = __ldg(reinterpret_cast<const float4*>(col_s_gu + c + 4));
                const float4 su0 = __ldg(reinterpret_cast<const float4*>(col_s_gu + mlp + c));
                const float4 su1 = __ldg(reinterpret_cast<const float4*>(col_s_gu + mlp + c + 4));
                gf[0] *= (rs * sg0.x); gf[1] *= (rs * sg0.y); gf[2] *= (rs * sg0.z); gf[3] *= (rs * sg0.w);
                gf[4] *= (rs * sg1.x); gf[5] *= (rs * sg1.y); gf[6] *= (rs * sg1.z); gf[7] *= (rs * sg1.w);
                uf[0] *= (rs * su0.x); uf[1] *= (rs * su0.y); uf[2] *= (rs * su0.z); uf[3] *= (rs * su0.w);
                uf[4] *= (rs * su1.x); uf[5] *= (rs * su1.y); uf[6] *= (rs * su1.z); uf[7] *= (rs * su1.w);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    gf[i] *= rs;
                    uf[i] *= rs;
                }
            }
            if (bias_f32 != nullptr) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    gf[i] += __ldg(bias_f32 + c + i);
                    uf[i] += __ldg(bias_f32 + mlp + c + i);
                }
            }
            Bf16Vec8 yv = fp8_pack_f32x8_to_bf16(
                fp8_silu_f32(fp8_round_f32_via_bf16(gf[0])) * fp8_round_f32_via_bf16(uf[0]),
                fp8_silu_f32(fp8_round_f32_via_bf16(gf[1])) * fp8_round_f32_via_bf16(uf[1]),
                fp8_silu_f32(fp8_round_f32_via_bf16(gf[2])) * fp8_round_f32_via_bf16(uf[2]),
                fp8_silu_f32(fp8_round_f32_via_bf16(gf[3])) * fp8_round_f32_via_bf16(uf[3]),
                fp8_silu_f32(fp8_round_f32_via_bf16(gf[4])) * fp8_round_f32_via_bf16(uf[4]),
                fp8_silu_f32(fp8_round_f32_via_bf16(gf[5])) * fp8_round_f32_via_bf16(uf[5]),
                fp8_silu_f32(fp8_round_f32_via_bf16(gf[6])) * fp8_round_f32_via_bf16(uf[6]),
                fp8_silu_f32(fp8_round_f32_via_bf16(gf[7])) * fp8_round_f32_via_bf16(uf[7]));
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
            *reinterpret_cast<uint4*>(r_out + c) = convert_bf16_vec8_scaled(act_regs[p], inv_s);
        }
    }
}

__global__ __launch_bounds__(256) void fp8_rescale_swiglu_rowscale_pack_stream_kernel(
    const float* __restrict__ in_gu_f32,
    const float* __restrict__ row_s,
    const float* __restrict__ col_s_gu,
    const float* __restrict__ bias_f32,
    half* __restrict__ out_fp16,
    float* __restrict__ out_scales,
    int64_t rows,
    int64_t mlp,
    float scalar_prod) {

    __shared__ uint16_t warp_max[8];
    __shared__ float s_inv;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;

    const float rs = scalar_prod * ((row_s != nullptr) ? __ldg(row_s + row) : 1.0f);
    const float* r_gate = in_gu_f32 + row * (2 * mlp);
    const float* r_up = r_gate + mlp;
    half* r_out = out_fp16 + row * mlp;

    uint16_t m = 0u;
    for (int64_t c = tid; c < mlp; c += 256) {
        float sg = (col_s_gu != nullptr) ? __ldg(col_s_gu + c) : 1.0f;
        float su = (col_s_gu != nullptr) ? __ldg(col_s_gu + mlp + c) : 1.0f;
        float gv = r_gate[c] * (rs * sg) + ((bias_f32 != nullptr) ? __ldg(bias_f32 + c) : 0.0f);
        float uv = r_up[c] * (rs * su) + ((bias_f32 != nullptr) ? __ldg(bias_f32 + mlp + c) : 0.0f);
        uint16_t y = fp8_f32_to_bf16_bits(fp8_silu_f32(fp8_round_f32_via_bf16(gv)) * fp8_round_f32_via_bf16(uv));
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
        float sg = (col_s_gu != nullptr) ? __ldg(col_s_gu + c) : 1.0f;
        float su = (col_s_gu != nullptr) ? __ldg(col_s_gu + mlp + c) : 1.0f;
        float gv = r_gate[c] * (rs * sg) + ((bias_f32 != nullptr) ? __ldg(bias_f32 + c) : 0.0f);
        float uv = r_up[c] * (rs * su) + ((bias_f32 != nullptr) ? __ldg(bias_f32 + mlp + c) : 0.0f);
        uint16_t y = fp8_f32_to_bf16_bits(fp8_silu_f32(fp8_round_f32_via_bf16(gv)) * fp8_round_f32_via_bf16(uv));
        r_out[c] = __float2half_rn(bf16_bits_to_f32(y) * inv_s);
    }
}

template <
    int BM, int BN, int WM, int WN, int THREADS, int MIN_BLOCKS,
    int A_MODE, bool TRANSPOSE_B, bool BLOCK128_SCALE>
void launch_fp8_tc_config(
    const void* A_raw, const uint8_t* B_u8,
    const float* scale_a, const float* scale_b, const float* bias_f32,
    void* C_out,
    int M, int N, int K,
    float alpha_a, float alpha_b,
    int a_scale_mode, bool b_is_2d_128,
    bool is_a_e5m2, bool is_b_e5m2,
    bool aligned_a, bool aligned_b,
    int out_dtype_code,
    const torch::TensorOptions& f32_opts,
    cudaStream_t stream,
    const void* res_ptr = nullptr) {

    constexpr size_t smem_bytes =
        sizeof(half) * (2 * BM * BK + 2 * BN * BK) +
        ((A_MODE == A_BF16) ? sizeof(float) * (2 * BM) : 0);

    auto kernel = sm75_fp8_tc_kernel<
        BM, BN, WM, WN, THREADS, MIN_BLOCKS, A_MODE, TRANSPOSE_B, BLOCK128_SCALE>;

    int grid_m = (M + BM - 1) / BM;
    int grid_n = (N + BN - 1) / BN;
    int64_t num_ctas64 = static_cast<int64_t>(grid_m) * grid_n;
    TORCH_CHECK(num_ctas64 <= 2147483647LL, "fp8_tc CTA grid exceeds CUDA maxGridSize.x");
    int num_ctas = static_cast<int>(num_ctas64);
    int num_k_tiles = (K + BK - 1) / BK;

    // Choose Split-K (aligned to 4 K-tiles = 128 elements) for skinny-M / small grids
    int split_k = 1;
    int num_k_groups4 = (num_k_tiles + 3) / 4;
    if (M <= 64 && num_ctas < 144 && num_k_groups4 >= 4) {
        int target = (216 + num_ctas - 1) / num_ctas;
        target = std::min(target, 8);
        target = std::min(target, num_k_groups4 / 2);
        if (target >= 2) {
            split_k = target;
        }
    }

    int kt_per_split = num_k_tiles;
    if (split_k > 1) {
        int groups_per_split = (num_k_groups4 + split_k - 1) / split_k;
        kt_per_split = groups_per_split * 4;
        split_k = (num_k_tiles + kt_per_split - 1) / kt_per_split;
    }

    if (split_k == 1) {
        dim3 grid(static_cast<unsigned int>(num_ctas), 1);
        kernel<<<grid, THREADS, smem_bytes, stream>>>(
            A_raw, B_u8, scale_a, scale_b, bias_f32, C_out,
            M, N, K, grid_m, grid_n, kt_per_split,
            alpha_a, alpha_b, a_scale_mode, b_is_2d_128,
            is_a_e5m2, is_b_e5m2, aligned_a, aligned_b, out_dtype_code, res_ptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        auto ws = torch::empty(
            {static_cast<int64_t>(split_k), static_cast<int64_t>(M), static_cast<int64_t>(N)}, f32_opts);
        dim3 grid(static_cast<unsigned int>(num_ctas), static_cast<unsigned int>(split_k));
        kernel<<<grid, THREADS, smem_bytes, stream>>>(
            A_raw, B_u8, scale_a, scale_b, bias_f32, ws.data_ptr<float>(),
            M, N, K, grid_m, grid_n, kt_per_split,
            alpha_a, alpha_b, a_scale_mode, b_is_2d_128,
            is_a_e5m2, is_b_e5m2, aligned_a, aligned_b, out_dtype_code, nullptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        size_t total = static_cast<size_t>(M) * N;
        unsigned int rblocks = static_cast<unsigned int>((total + 255) / 256);
        reduce_splitk_epilogue_kernel<<<rblocks, 256, 0, stream>>>(
            ws.data_ptr<float>(), scale_a, scale_b, bias_f32, C_out,
            M, N, split_k, alpha_a, alpha_b, !BLOCK128_SCALE, out_dtype_code, res_ptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

template <int A_MODE, bool TRANSPOSE_B, bool BLOCK128_SCALE>
void dispatch_tile_shape(
    const void* A_raw, const uint8_t* B_u8,
    const float* scale_a, const float* scale_b, const float* bias_f32,
    void* C_out,
    int M, int N, int K,
    float alpha_a, float alpha_b,
    int a_scale_mode, bool b_is_2d_128,
    bool is_a_e5m2, bool is_b_e5m2,
    bool aligned_a, bool aligned_b,
    int out_dtype_code,
    const torch::TensorOptions& f32_opts,
    cudaStream_t stream,
    const void* res_ptr = nullptr) {

    if (M <= 16) {
        launch_fp8_tc_config<16, 64, 16, 16, 128, 4, A_MODE, TRANSPOSE_B, BLOCK128_SCALE>(
            A_raw, B_u8, scale_a, scale_b, bias_f32, C_out,
            M, N, K, alpha_a, alpha_b, a_scale_mode, b_is_2d_128,
            is_a_e5m2, is_b_e5m2, aligned_a, aligned_b, out_dtype_code, f32_opts, stream, res_ptr);
    } else if (M <= 64) {
        launch_fp8_tc_config<64, 64, 32, 32, 128, 2, A_MODE, TRANSPOSE_B, BLOCK128_SCALE>(
            A_raw, B_u8, scale_a, scale_b, bias_f32, C_out,
            M, N, K, alpha_a, alpha_b, a_scale_mode, b_is_2d_128,
            is_a_e5m2, is_b_e5m2, aligned_a, aligned_b, out_dtype_code, f32_opts, stream, res_ptr);
    } else if (static_cast<int64_t>(M) * N < 1024LL * 1024LL) {
        constexpr int MED_MIN_BLOCKS = (!BLOCK128_SCALE && A_MODE != A_BF16) ? 2 : 1;
        launch_fp8_tc_config<128, 64, 32, 32, 256, MED_MIN_BLOCKS, A_MODE, TRANSPOSE_B, BLOCK128_SCALE>(
            A_raw, B_u8, scale_a, scale_b, bias_f32, C_out,
            M, N, K, alpha_a, alpha_b, a_scale_mode, b_is_2d_128,
            is_a_e5m2, is_b_e5m2, aligned_a, aligned_b, out_dtype_code, f32_opts, stream, res_ptr);
    } else {
        constexpr int LARGE_MIN_BLOCKS = (!BLOCK128_SCALE && TRANSPOSE_B && A_MODE != A_BF16) ? 2 : 1;
        launch_fp8_tc_config<128, 128, 32, 64, 256, LARGE_MIN_BLOCKS, A_MODE, TRANSPOSE_B, BLOCK128_SCALE>(
            A_raw, B_u8, scale_a, scale_b, bias_f32, C_out,
            M, N, K, alpha_a, alpha_b, a_scale_mode, b_is_2d_128,
            is_a_e5m2, is_b_e5m2, aligned_a, aligned_b, out_dtype_code, f32_opts, stream, res_ptr);
    }
}

template <bool BLOCK128_SCALE>
void dispatch_fp8_tc(
    int a_mode, bool transpose_b,
    const void* A_raw, const uint8_t* B_u8,
    const float* scale_a, const float* scale_b, const float* bias_f32,
    void* C_out,
    int M, int N, int K,
    float alpha_a, float alpha_b,
    int a_scale_mode, bool b_is_2d_128,
    bool is_a_e5m2, bool is_b_e5m2,
    bool aligned_a, bool aligned_b,
    int out_dtype_code,
    const torch::TensorOptions& f32_opts,
    cudaStream_t stream,
    const void* res_ptr = nullptr) {

    if (transpose_b) {
        if (a_mode == A_FP8) {
            dispatch_tile_shape<A_FP8, true, BLOCK128_SCALE>(
                A_raw, B_u8, scale_a, scale_b, bias_f32, C_out, M, N, K,
                alpha_a, alpha_b, a_scale_mode, b_is_2d_128,
                is_a_e5m2, is_b_e5m2, aligned_a, aligned_b, out_dtype_code, f32_opts, stream, res_ptr);
        } else if (a_mode == A_FP16) {
            dispatch_tile_shape<A_FP16, true, BLOCK128_SCALE>(
                A_raw, B_u8, scale_a, scale_b, bias_f32, C_out, M, N, K,
                alpha_a, alpha_b, a_scale_mode, b_is_2d_128,
                is_a_e5m2, is_b_e5m2, aligned_a, aligned_b, out_dtype_code, f32_opts, stream, res_ptr);
        } else {
            dispatch_tile_shape<A_BF16, true, BLOCK128_SCALE>(
                A_raw, B_u8, scale_a, scale_b, bias_f32, C_out, M, N, K,
                alpha_a, alpha_b, a_scale_mode, b_is_2d_128,
                is_a_e5m2, is_b_e5m2, aligned_a, aligned_b, out_dtype_code, f32_opts, stream, res_ptr);
        }
    } else {
        if (a_mode == A_FP8) {
            dispatch_tile_shape<A_FP8, false, BLOCK128_SCALE>(
                A_raw, B_u8, scale_a, scale_b, bias_f32, C_out, M, N, K,
                alpha_a, alpha_b, a_scale_mode, b_is_2d_128,
                is_a_e5m2, is_b_e5m2, aligned_a, aligned_b, out_dtype_code, f32_opts, stream, res_ptr);
        } else if (a_mode == A_FP16) {
            dispatch_tile_shape<A_FP16, false, BLOCK128_SCALE>(
                A_raw, B_u8, scale_a, scale_b, bias_f32, C_out, M, N, K,
                alpha_a, alpha_b, a_scale_mode, b_is_2d_128,
                is_a_e5m2, is_b_e5m2, aligned_a, aligned_b, out_dtype_code, f32_opts, stream, res_ptr);
        } else {
            dispatch_tile_shape<A_BF16, false, BLOCK128_SCALE>(
                A_raw, B_u8, scale_a, scale_b, bias_f32, C_out, M, N, K,
                alpha_a, alpha_b, a_scale_mode, b_is_2d_128,
                is_a_e5m2, is_b_e5m2, aligned_a, aligned_b, out_dtype_code, f32_opts, stream, res_ptr);
        }
    }
}

int parse_out_dtype(const std::string& out_dtype, at::ScalarType& out_st) {
    if (out_dtype == "fp16") {
        out_st = at::kHalf;
        return OUT_FP16_CODE;
    }
    if (out_dtype == "bf16") {
        out_st = at::kBFloat16;
        return OUT_BF16_CODE;
    }
    if (out_dtype == "fp32") {
        out_st = at::kFloat;
        return OUT_FP32_CODE;
    }
    TORCH_CHECK(false, "out_dtype must be 'fp16', 'bf16', or 'fp32'");
}

bool is_fp8_type(at::ScalarType st, bool& is_e5m2) {
    if (st == at::kFloat8_e4m3fn) {
        is_e5m2 = false;
        return true;
    }
    if (st == at::kFloat8_e5m2) {
        is_e5m2 = true;
        return true;
    }
    return false;
}

torch::Tensor unpack_fp8_tensor_to_fp16(const torch::Tensor& x, bool is_e5m2, cudaStream_t stream) {
    auto out = torch::empty(x.sizes(), x.options().dtype(at::kHalf));
    size_t numel = static_cast<size_t>(x.numel());
    if (numel == 0) {
        return out;
    }
    const uint8_t* in_ptr = static_cast<const uint8_t*>(x.data_ptr());
    half* out_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());
    bool aligned16 = ((reinterpret_cast<uintptr_t>(in_ptr) % 16) == 0) &&
                     ((reinterpret_cast<uintptr_t>(out_ptr) % 16) == 0);
    unsigned int blocks = static_cast<unsigned int>(((numel + 15) / 16 + 255) / 256);
    unpack_fp8_to_fp16_kernel<<<blocks, 256, 0, stream>>>(in_ptr, out_ptr, numel, is_e5m2, aligned16);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor run_cublas_fp8_outer(
    const torch::Tensor& a,
    const torch::Tensor& b,
    int a_mode,
    bool is_a_e5m2,
    bool is_b_e5m2,
    const float* scale_a_ptr,
    const float* scale_b_ptr,
    float alpha_a,
    float alpha_b,
    const float* bias_ptr,
    const void* res_ptr,
    bool transpose_b,
    int out_dtype_code,
    at::ScalarType out_st,
    cudaStream_t stream) {

    const int M = static_cast<int>(a.size(0));
    const int K = static_cast<int>(a.size(1));
    const int N = transpose_b ? static_cast<int>(b.size(0)) : static_cast<int>(b.size(1));

    torch::Tensor a_fp16;
    torch::Tensor row_exp_a;
    const float* row_exp_a_ptr = nullptr;

    if (a_mode == A_FP16) {
        a_fp16 = a;
    } else if (a_mode == A_FP8) {
        a_fp16 = unpack_fp8_tensor_to_fp16(a, is_a_e5m2, stream);
    } else {
        a_fp16 = torch::empty({M, K}, a.options().dtype(at::kHalf));
        row_exp_a = torch::empty({M}, a.options().dtype(at::kFloat));
        const uint16_t* a_bf16_ptr = reinterpret_cast<const uint16_t*>(a.data_ptr<at::BFloat16>());
        bool aligned8 = ((reinterpret_cast<uintptr_t>(a_bf16_ptr) % 16) == 0) && ((K % 8) == 0);
        quantize_bf16_rowscale_kernel<<<M, 256, 0, stream>>>(
            a_bf16_ptr,
            reinterpret_cast<half*>(a_fp16.data_ptr<at::Half>()),
            row_exp_a.data_ptr<float>(),
            M, K, aligned8);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        row_exp_a_ptr = row_exp_a.data_ptr<float>();
    }

    torch::Tensor b_fp16 = unpack_fp8_tensor_to_fp16(b, is_b_e5m2, stream);

    float scalar_prod = alpha_a * alpha_b;
    const bool pure_scalar_fp32 =
        (out_dtype_code == OUT_FP32_CODE) &&
        (scale_a_ptr == nullptr) &&
        (scale_b_ptr == nullptr) &&
        (row_exp_a_ptr == nullptr) &&
        (bias_ptr == nullptr) &&
        (res_ptr == nullptr);

    auto c_f32 = torch::empty({M, N}, a.options().dtype(at::kFloat));
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    const float gemm_alpha = pure_scalar_fp32 ? scalar_prod : 1.0f;
    const float gemm_beta = 0.0f;

    cublasStatus_t status;
    if (transpose_b) {
        status = cublasGemmEx(
            handle,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &gemm_alpha,
            b_fp16.data_ptr<at::Half>(), CUDA_R_16F, K,
            a_fp16.data_ptr<at::Half>(), CUDA_R_16F, K,
            &gemm_beta,
            c_f32.data_ptr<float>(), CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        status = cublasGemmEx(
            handle,
            CUBLAS_OP_N, CUBLAS_OP_N,
            N, M, K,
            &gemm_alpha,
            b_fp16.data_ptr<at::Half>(), CUDA_R_16F, N,
            a_fp16.data_ptr<at::Half>(), CUDA_R_16F, K,
            &gemm_beta,
            c_f32.data_ptr<float>(), CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cublasGemmEx failed in turing_fp8_gemm cublas mode");

    if (pure_scalar_fp32) {
        return c_f32;
    }

    size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    size_t work = ((N & 1) == 0) ? (total >> 1) : total;
    unsigned int blocks = static_cast<unsigned int>((work + 255) / 256);
    if (out_dtype_code == OUT_FP32_CODE) {
        epilogue_scale_bias_cast_kernel<<<blocks, 256, 0, stream>>>(
            c_f32.data_ptr<float>(), scale_a_ptr, row_exp_a_ptr, scale_b_ptr, bias_ptr,
            c_f32.data_ptr<float>(), M, N, scalar_prod, OUT_FP32_CODE, res_ptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return c_f32;
    }

    auto out_c = torch::empty({M, N}, a.options().dtype(out_st));
    epilogue_scale_bias_cast_kernel<<<blocks, 256, 0, stream>>>(
        c_f32.data_ptr<float>(), scale_a_ptr, row_exp_a_ptr, scale_b_ptr, bias_ptr,
        out_c.data_ptr(), M, N, scalar_prod, out_dtype_code, res_ptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_c;
}

} // namespace

torch::Tensor unpack_fp8_to_fp16(const torch::Tensor& x) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "x must be a contiguous CUDA tensor");
    bool is_e5m2 = false;
    TORCH_CHECK(is_fp8_type(x.scalar_type(), is_e5m2), "x must be float8_e4m3fn or float8_e5m2");
    c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    return unpack_fp8_tensor_to_fp16(x, is_e5m2, stream);
}

torch::Tensor turing_fp8_gemm_ext(
    const torch::Tensor& a,
    const torch::Tensor& b,
    const c10::optional<torch::Tensor>& scale_a_opt,
    const c10::optional<torch::Tensor>& scale_b_opt,
    double alpha_a_d,
    double alpha_b_d,
    const c10::optional<torch::Tensor>& bias_opt,
    bool transpose_b,
    const std::string& mode,
    const std::string& out_dtype,
    const c10::optional<torch::Tensor>& res_opt) {

    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "a and b must be CUDA tensors");
    TORCH_CHECK(a.device() == b.device(), "a and b must be on the same CUDA device");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "a and b must be 2D tensors");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "a and b must be contiguous");

    bool is_a_e5m2 = false;
    bool is_b_e5m2 = false;
    int a_mode = A_FP8;
    if (is_fp8_type(a.scalar_type(), is_a_e5m2)) {
        a_mode = A_FP8;
    } else if (a.scalar_type() == at::kHalf) {
        a_mode = A_FP16;
    } else if (a.scalar_type() == at::kBFloat16) {
        a_mode = A_BF16;
    } else {
        TORCH_CHECK(false, "a must have dtype float8_e4m3fn, float8_e5m2, float16, or bfloat16");
    }
    TORCH_CHECK(is_fp8_type(b.scalar_type(), is_b_e5m2),
                "b must have dtype float8_e4m3fn or float8_e5m2");

    const int64_t M64 = a.size(0);
    const int64_t K64 = a.size(1);
    const int64_t b_k = transpose_b ? b.size(1) : b.size(0);
    const int64_t N64 = transpose_b ? b.size(0) : b.size(1);
    TORCH_CHECK(K64 == b_k, "inner K dimension mismatch between a and b");
    TORCH_CHECK(M64 >= 1 && M64 <= MAX_DIM && N64 >= 1 && N64 <= MAX_DIM && K64 >= 1 && K64 <= MAX_DIM,
                "M, N, K must be within [1, 2^30]");

    at::ScalarType out_st = at::kBFloat16;
    const int out_dtype_code = parse_out_dtype(out_dtype, out_st);
    TORCH_CHECK(mode == "fused" || mode == "fused_rowscale" || mode == "cublas",
                "ext mode must be 'fused', 'fused_rowscale', or 'cublas'");

    c10::cuda::CUDAGuard device_guard(a.device());
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5),
                "turing_fp8_gemm requires SM 7.5 or newer");

    const float* scale_a_ptr = nullptr;
    if (scale_a_opt.has_value() && scale_a_opt->defined()) {
        TORCH_CHECK(scale_a_opt->is_cuda() && scale_a_opt->is_contiguous() &&
                    scale_a_opt->scalar_type() == at::kFloat && scale_a_opt->numel() == M64,
                    "scale_a_opt in outer mode must be contiguous CUDA float32 of length M");
        scale_a_ptr = scale_a_opt->data_ptr<float>();
    }
    const float* scale_b_ptr = nullptr;
    if (scale_b_opt.has_value() && scale_b_opt->defined()) {
        TORCH_CHECK(scale_b_opt->is_cuda() && scale_b_opt->is_contiguous() &&
                    scale_b_opt->scalar_type() == at::kFloat && scale_b_opt->numel() == N64,
                    "scale_b_opt in outer mode must be contiguous CUDA float32 of length N");
        scale_b_ptr = scale_b_opt->data_ptr<float>();
    }
    const float* bias_ptr = nullptr;
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda() && bias_opt->is_contiguous() &&
                    bias_opt->scalar_type() == at::kFloat && bias_opt->numel() == N64,
                    "bias_opt must be contiguous CUDA float32 of length N");
        bias_ptr = bias_opt->data_ptr<float>();
    }

    const void* res_ptr = nullptr;
    if (res_opt.has_value() && res_opt->defined()) {
        TORCH_CHECK(res_opt->is_cuda() && res_opt->device() == a.device() && res_opt->is_contiguous() &&
                    res_opt->scalar_type() == out_st && res_opt->numel() == M64 * N64,
                    "res_opt must be contiguous CUDA tensor matching output shape and dtype");
        res_ptr = res_opt->data_ptr();
    }

    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);
    const float alpha_a = static_cast<float>(alpha_a_d);
    const float alpha_b = static_cast<float>(alpha_b_d);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (mode == "cublas") {
        return run_cublas_fp8_outer(
            a, b, a_mode, is_a_e5m2, is_b_e5m2,
            scale_a_ptr, scale_b_ptr, alpha_a, alpha_b, bias_ptr, res_ptr,
            transpose_b, out_dtype_code, out_st, stream);
    }

    auto out_c = torch::empty({M64, N64}, a.options().dtype(out_st));
    const uint8_t* b_ptr = static_cast<const uint8_t*>(b.data_ptr());
    const int b_inner = transpose_b ? K : N;
    const bool aligned_b = ((reinterpret_cast<uintptr_t>(b_ptr) % 16) == 0) && ((b_inner % 16) == 0);

    if (mode == "fused_rowscale" && a_mode == A_BF16) {
        auto a_fp16 = torch::empty({M64, K64}, a.options().dtype(at::kHalf));
        auto row_exp_a = torch::empty({M64}, a.options().dtype(at::kFloat));
        const uint16_t* a_bf_ptr = reinterpret_cast<const uint16_t*>(a.data_ptr<at::BFloat16>());
        const bool aligned8 = ((reinterpret_cast<uintptr_t>(a_bf_ptr) % 16) == 0) && ((K % 8) == 0);
        quantize_bf16_rowscale_kernel<<<M, 256, 0, stream>>>(
            a_bf_ptr,
            reinterpret_cast<half*>(a_fp16.data_ptr<at::Half>()),
            row_exp_a.data_ptr<float>(),
            M64, K64, aligned8,
            scale_a_ptr, alpha_a);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const void* a_fp16_ptr = a_fp16.data_ptr();
        const bool aligned_a_fp16 = ((reinterpret_cast<uintptr_t>(a_fp16_ptr) % 16) == 0) && ((K % 8) == 0);
        dispatch_fp8_tc<false>(
            A_FP16, transpose_b,
            a_fp16_ptr, b_ptr,
            row_exp_a.data_ptr<float>(), scale_b_ptr, bias_ptr,
            out_c.data_ptr(),
            M, N, K,
            1.0f, alpha_b,
            A_SCALE_SCALAR, false,
            false, is_b_e5m2,
            aligned_a_fp16, aligned_b,
            out_dtype_code,
            a.options().dtype(at::kFloat),
            stream,
            res_ptr);
        return out_c;
    }

    const void* a_ptr = a.data_ptr();
    bool aligned_a = false;
    if (a_mode == A_FP8) {
        aligned_a = ((reinterpret_cast<uintptr_t>(a_ptr) % 16) == 0) && ((K % 16) == 0);
    } else {
        aligned_a = ((reinterpret_cast<uintptr_t>(a_ptr) % 16) == 0) && ((K % 8) == 0);
    }

    dispatch_fp8_tc<false>(
        a_mode, transpose_b,
        a_ptr, b_ptr,
        scale_a_ptr, scale_b_ptr, bias_ptr,
        out_c.data_ptr(),
        M, N, K,
        alpha_a, alpha_b,
        A_SCALE_SCALAR, false,
        is_a_e5m2, is_b_e5m2,
        aligned_a, aligned_b,
        out_dtype_code,
        a.options().dtype(at::kFloat),
        stream,
        res_ptr);
    return out_c;
}

torch::Tensor turing_fp8_block128_gemm_ext(
    const torch::Tensor& a,
    const torch::Tensor& b,
    const c10::optional<torch::Tensor>& scale_a_opt,
    double alpha_a_d,
    int64_t a_scale_mode_i64,
    const torch::Tensor& scale_b,
    bool b_is_2d_128,
    const c10::optional<torch::Tensor>& bias_opt,
    bool transpose_b,
    const std::string& mode,
    const std::string& out_dtype,
    const c10::optional<torch::Tensor>& res_opt) {

    TORCH_CHECK(a.is_cuda() && b.is_cuda() && scale_b.is_cuda(), "a, b, and scale_b must be CUDA tensors");
    TORCH_CHECK(a.device() == b.device() && a.device() == scale_b.device(),
                "a, b, and scale_b must be on the same CUDA device");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "a and b must be 2D tensors");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && scale_b.is_contiguous(),
                "a, b, and scale_b must be contiguous");
    TORCH_CHECK(scale_b.scalar_type() == at::kFloat, "scale_b must be float32");

    bool is_a_e5m2 = false;
    bool is_b_e5m2 = false;
    int a_mode = A_FP8;
    if (is_fp8_type(a.scalar_type(), is_a_e5m2)) {
        a_mode = A_FP8;
    } else if (a.scalar_type() == at::kHalf) {
        a_mode = A_FP16;
    } else if (a.scalar_type() == at::kBFloat16) {
        a_mode = A_BF16;
    } else {
        TORCH_CHECK(false, "a must have dtype float8_e4m3fn, float8_e5m2, float16, or bfloat16");
    }
    TORCH_CHECK(is_fp8_type(b.scalar_type(), is_b_e5m2),
                "b must have dtype float8_e4m3fn or float8_e5m2");

    const int64_t M64 = a.size(0);
    const int64_t K64 = a.size(1);
    const int64_t b_k = transpose_b ? b.size(1) : b.size(0);
    const int64_t N64 = transpose_b ? b.size(0) : b.size(1);
    TORCH_CHECK(K64 == b_k, "inner K dimension mismatch between a and b");
    TORCH_CHECK(M64 >= 1 && M64 <= MAX_DIM && N64 >= 1 && N64 <= MAX_DIM && K64 >= 1 && K64 <= MAX_DIM,
                "M, N, K must be within [1, 2^30]");

    const int64_t num_kb = (K64 + 127) / 128;
    const int64_t ceil_n128 = (N64 + 127) / 128;
    const int64_t expected_n_dim = b_is_2d_128 ? ceil_n128 : N64;
    if (transpose_b) {
        TORCH_CHECK(scale_b.dim() == 2 && scale_b.size(0) == expected_n_dim && scale_b.size(1) == num_kb,
                    "scale_b shape mismatch for transpose_b=True block128");
    } else {
        TORCH_CHECK(scale_b.dim() == 2 && scale_b.size(0) == num_kb && scale_b.size(1) == expected_n_dim,
                    "scale_b shape mismatch for transpose_b=False block128");
    }

    const int a_scale_mode = static_cast<int>(a_scale_mode_i64);
    const float* scale_a_ptr = nullptr;
    if (a_scale_mode == A_SCALE_ROW) {
        TORCH_CHECK(scale_a_opt.has_value() && scale_a_opt->is_cuda() && scale_a_opt->is_contiguous() &&
                    scale_a_opt->scalar_type() == at::kFloat && scale_a_opt->numel() == M64,
                    "scale_a in row mode must be contiguous CUDA float32 of length M");
        scale_a_ptr = scale_a_opt->data_ptr<float>();
    } else if (a_scale_mode == A_SCALE_BLOCK128) {
        TORCH_CHECK(scale_a_opt.has_value() && scale_a_opt->is_cuda() && scale_a_opt->is_contiguous() &&
                    scale_a_opt->scalar_type() == at::kFloat &&
                    scale_a_opt->dim() == 2 && scale_a_opt->size(0) == M64 && scale_a_opt->size(1) == num_kb,
                    "scale_a in block128 mode must be contiguous CUDA float32 of shape [M, ceil(K/128)]");
        scale_a_ptr = scale_a_opt->data_ptr<float>();
    }

    const float* bias_ptr = nullptr;
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda() && bias_opt->is_contiguous() &&
                    bias_opt->scalar_type() == at::kFloat && bias_opt->numel() == N64,
                    "bias_opt must be contiguous CUDA float32 of length N");
        bias_ptr = bias_opt->data_ptr<float>();
    }

    at::ScalarType out_st = at::kBFloat16;
    const int out_dtype_code = parse_out_dtype(out_dtype, out_st);
    TORCH_CHECK(mode == "fused" || mode == "cublas", "ext mode must be 'fused' or 'cublas'");

    const void* res_ptr = nullptr;
    if (res_opt.has_value() && res_opt->defined()) {
        TORCH_CHECK(res_opt->is_cuda() && res_opt->device() == a.device() && res_opt->is_contiguous() &&
                    res_opt->scalar_type() == out_st && res_opt->numel() == M64 * N64,
                    "res_opt must be contiguous CUDA tensor matching output shape and dtype");
        res_ptr = res_opt->data_ptr();
    }

    c10::cuda::CUDAGuard device_guard(a.device());
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5),
                "turing_fp8_block128_gemm requires SM 7.5 or newer");

    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);
    const float alpha_a = static_cast<float>(alpha_a_d);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (mode == "cublas") {
        // cuBLAS block-128 baseline: dequantize block-scaled operands with exact 2^E per-row normalization
        torch::Tensor a_fp16;
        torch::Tensor row_exp_a;
        const float* row_s1_ptr = nullptr;
        const float* row_s2_ptr = nullptr;
        float scalar_prod = 1.0f;

        if (a_mode == A_FP8) {
            a_fp16 = torch::empty({M, K}, a.options().dtype(at::kHalf));
            row_exp_a = torch::empty({M}, a.options().dtype(at::kFloat));
            unpack_fp8_block128_rowscale_kernel<<<M, 256, 0, stream>>>(
                static_cast<const uint8_t*>(a.data_ptr()),
                scale_a_ptr,
                reinterpret_cast<half*>(a_fp16.data_ptr<at::Half>()),
                row_exp_a.data_ptr<float>(),
                M, K, static_cast<int>(num_kb), alpha_a, a_scale_mode, is_a_e5m2);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            row_s1_ptr = row_exp_a.data_ptr<float>();
        } else if (a_mode == A_FP16) {
            if (a_scale_mode == A_SCALE_BLOCK128) {
                auto a_scaled_bf16 = (a.to(at::kFloat) *
                    scale_a_opt->repeat_interleave(128, 1).slice(1, 0, K)).to(at::kBFloat16).contiguous();
                a_fp16 = torch::empty({M, K}, a.options().dtype(at::kHalf));
                row_exp_a = torch::empty({M}, a.options().dtype(at::kFloat));
                const uint16_t* ptr = reinterpret_cast<const uint16_t*>(a_scaled_bf16.data_ptr<at::BFloat16>());
                bool aligned8 = ((reinterpret_cast<uintptr_t>(ptr) % 16) == 0) && ((K % 8) == 0);
                quantize_bf16_rowscale_kernel<<<M, 256, 0, stream>>>(
                    ptr, reinterpret_cast<half*>(a_fp16.data_ptr<at::Half>()),
                    row_exp_a.data_ptr<float>(), M, K, aligned8);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                row_s1_ptr = row_exp_a.data_ptr<float>();
            } else {
                a_fp16 = a;
                if (a_scale_mode == A_SCALE_ROW) row_s1_ptr = scale_a_ptr;
                else scalar_prod = alpha_a;
            }
        } else {
            torch::Tensor a_bf = a;
            if (a_scale_mode == A_SCALE_BLOCK128) {
                a_bf = (a.to(at::kFloat) *
                    scale_a_opt->repeat_interleave(128, 1).slice(1, 0, K)).to(at::kBFloat16).contiguous();
            }
            a_fp16 = torch::empty({M, K}, a.options().dtype(at::kHalf));
            row_exp_a = torch::empty({M}, a.options().dtype(at::kFloat));
            const uint16_t* ptr = reinterpret_cast<const uint16_t*>(a_bf.data_ptr<at::BFloat16>());
            bool aligned8 = ((reinterpret_cast<uintptr_t>(ptr) % 16) == 0) && ((K % 8) == 0);
            quantize_bf16_rowscale_kernel<<<M, 256, 0, stream>>>(
                ptr, reinterpret_cast<half*>(a_fp16.data_ptr<at::Half>()),
                row_exp_a.data_ptr<float>(), M, K, aligned8);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            row_s1_ptr = row_exp_a.data_ptr<float>();
            if (a_scale_mode == A_SCALE_ROW) row_s2_ptr = scale_a_ptr;
            else if (a_scale_mode == A_SCALE_SCALAR) scalar_prod = alpha_a;
        }

        torch::Tensor b_nk = transpose_b ? b : b.t().contiguous();
        torch::Tensor sb_nk = transpose_b ? scale_b : scale_b.t().contiguous();
        auto b_nk_fp16 = torch::empty({N, K}, b.options().dtype(at::kHalf));
        auto col_exp_b = torch::empty({N}, b.options().dtype(at::kFloat));
        unpack_fp8_block128_rowscale_kernel<<<N, 256, 0, stream>>>(
            static_cast<const uint8_t*>(b_nk.data_ptr()),
            sb_nk.data_ptr<float>(),
            reinterpret_cast<half*>(b_nk_fp16.data_ptr<at::Half>()),
            col_exp_b.data_ptr<float>(),
            N, K, static_cast<int>(num_kb), 1.0f, b_is_2d_128 ? 3 : 2, is_b_e5m2);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        auto c_f32 = torch::empty({M, N}, a.options().dtype(at::kFloat));
        cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
        const float one = 1.0f;
        const float zero = 0.0f;
        cublasStatus_t status = cublasGemmEx(
            handle,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &one,
            b_nk_fp16.data_ptr<at::Half>(), CUDA_R_16F, K,
            a_fp16.data_ptr<at::Half>(), CUDA_R_16F, K,
            &zero,
            c_f32.data_ptr<float>(), CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cublasGemmEx failed in block128 cublas mode");

        size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
        size_t work = ((N & 1) == 0) ? (total >> 1) : total;
        unsigned int blocks = static_cast<unsigned int>((work + 255) / 256);
        if (out_dtype_code == OUT_FP32_CODE) {
            epilogue_scale_bias_cast_kernel<<<blocks, 256, 0, stream>>>(
                c_f32.data_ptr<float>(), row_s1_ptr, row_s2_ptr, col_exp_b.data_ptr<float>(),
                bias_ptr, c_f32.data_ptr<float>(), M, N, scalar_prod, OUT_FP32_CODE, res_ptr);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return c_f32;
        }
        auto out_c = torch::empty({M, N}, a.options().dtype(out_st));
        epilogue_scale_bias_cast_kernel<<<blocks, 256, 0, stream>>>(
            c_f32.data_ptr<float>(), row_s1_ptr, row_s2_ptr, col_exp_b.data_ptr<float>(),
            bias_ptr, out_c.data_ptr(), M, N, scalar_prod, out_dtype_code, res_ptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out_c;
    }

    auto out_c = torch::empty({M64, N64}, a.options().dtype(out_st));
    const void* a_ptr = a.data_ptr();
    const uint8_t* b_ptr = static_cast<const uint8_t*>(b.data_ptr());

    bool aligned_a = false;
    if (a_mode == A_FP8) {
        aligned_a = ((reinterpret_cast<uintptr_t>(a_ptr) % 16) == 0) && ((K % 16) == 0);
    } else {
        aligned_a = ((reinterpret_cast<uintptr_t>(a_ptr) % 16) == 0) && ((K % 8) == 0);
    }
    const int b_inner = transpose_b ? K : N;
    const bool aligned_b = ((reinterpret_cast<uintptr_t>(b_ptr) % 16) == 0) && ((b_inner % 16) == 0);

    dispatch_fp8_tc<true>(
        a_mode, transpose_b,
        a_ptr, b_ptr,
        scale_a_ptr, scale_b.data_ptr<float>(), bias_ptr,
        out_c.data_ptr(),
        M, N, K,
        alpha_a, 1.0f,
        a_scale_mode, b_is_2d_128,
        is_a_e5m2, is_b_e5m2,
        aligned_a, aligned_b,
        out_dtype_code,
        a.options().dtype(at::kFloat),
        stream,
        res_ptr);
    return out_c;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> turing_fp8_qkv_cublas_prepacked_x_ext(
    const torch::Tensor& x_fp16,
    const torch::Tensor& s_x,
    const torch::Tensor& b_qkv_fp8,
    const c10::optional<torch::Tensor>& scale_b_opt,
    double alpha_b_d,
    const c10::optional<torch::Tensor>& bias_opt,
    int64_t n0,
    int64_t n1,
    int64_t n2) {

    TORCH_CHECK(x_fp16.is_cuda() && s_x.is_cuda() && b_qkv_fp8.is_cuda(),
                "x_fp16, s_x, and b_qkv_fp8 must be CUDA tensors");
    TORCH_CHECK(x_fp16.scalar_type() == at::kHalf && x_fp16.dim() == 2 && x_fp16.is_contiguous(),
                "x_fp16 must be 2D contiguous CUDA float16 [M, K]");
    bool is_b_e5m2 = false;
    TORCH_CHECK(is_fp8_type(b_qkv_fp8.scalar_type(), is_b_e5m2) && b_qkv_fp8.dim() == 2 && b_qkv_fp8.is_contiguous(),
                "b_qkv_fp8 must be 2D contiguous FP8 [N_qkv, K]");
    TORCH_CHECK(s_x.scalar_type() == at::kFloat && s_x.is_contiguous(),
                "s_x must be contiguous CUDA float32");

    const int64_t M64 = x_fp16.size(0);
    const int64_t K64 = x_fp16.size(1);
    const int64_t N_tot = n0 + n1 + n2;
    TORCH_CHECK(n0 >= 1 && n1 >= 1 && n2 >= 1 && b_qkv_fp8.size(0) == N_tot && b_qkv_fp8.size(1) == K64,
                "b_qkv_fp8 shape mismatch against (n0 + n1 + n2, K)");
    TORCH_CHECK(M64 >= 1 && M64 <= MAX_DIM && N_tot <= MAX_DIM && K64 >= 1 && K64 <= MAX_DIM,
                "M, N_tot, K must be within [1, 2^30]");
    TORCH_CHECK(s_x.numel() == M64, "s_x numel must equal M");

    const float* scale_b_ptr = nullptr;
    if (scale_b_opt.has_value() && scale_b_opt->defined()) {
        TORCH_CHECK(scale_b_opt->is_cuda() && scale_b_opt->is_contiguous() &&
                    scale_b_opt->scalar_type() == at::kFloat && scale_b_opt->numel() == N_tot,
                    "scale_b_opt must be contiguous CUDA float32 of length N_tot");
        scale_b_ptr = scale_b_opt->data_ptr<float>();
    }
    const float* bias_ptr = nullptr;
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda() && bias_opt->is_contiguous() &&
                    bias_opt->scalar_type() == at::kFloat && bias_opt->numel() == N_tot,
                    "bias_opt must be contiguous CUDA float32 of length N_tot");
        bias_ptr = bias_opt->data_ptr<float>();
    }

    c10::cuda::CUDAGuard device_guard(x_fp16.device());
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5), "requires SM 7.5 or newer");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();

    torch::Tensor b_fp16 = unpack_fp8_tensor_to_fp16(b_qkv_fp8, is_b_e5m2, stream);
    auto c_f32 = torch::empty({M64, N_tot}, x_fp16.options().dtype(at::kFloat));
    const float one = 1.0f;
    const float zero = 0.0f;
    TORCH_CHECK(
        cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(N_tot), static_cast<int>(M64), static_cast<int>(K64),
            &one,
            b_fp16.data_ptr<at::Half>(), CUDA_R_16F, static_cast<int>(K64),
            x_fp16.data_ptr<at::Half>(), CUDA_R_16F, static_cast<int>(K64),
            &zero,
            c_f32.data_ptr<float>(), CUDA_R_32F, static_cast<int>(N_tot),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
        "cublasGemmEx failed in turing_fp8_qkv_cublas_prepacked_x");

    auto bf16_opts = x_fp16.options().dtype(at::kBFloat16);
    auto out0 = torch::empty({M64, n0}, bf16_opts);
    auto out1 = torch::empty({M64, n1}, bf16_opts);
    auto out2 = torch::empty({M64, n2}, bf16_opts);

    const size_t total = static_cast<size_t>(M64) * static_cast<size_t>(N_tot);
    const size_t blocks = (total + 255) / 256;
    TORCH_CHECK(blocks <= 2147483647ULL, "fp8 qkv split epilogue grid exceeds CUDA maxGridSize.x");

    epilogue_split3_scale_bias_bf16_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        c_f32.data_ptr<float>(),
        s_x.data_ptr<float>(),
        scale_b_ptr,
        bias_ptr,
        reinterpret_cast<__nv_bfloat16*>(out0.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out1.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out2.data_ptr<at::BFloat16>()),
        M64, n0, n1, n2, static_cast<float>(alpha_b_d));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out0, out1, out2};
}

std::tuple<torch::Tensor, torch::Tensor> turing_fp8_gate_up_swiglu_pack_cublas_prepacked_x_ext(
    const torch::Tensor& x_fp16,
    const torch::Tensor& s_x,
    const torch::Tensor& b_gu_fp8,
    const c10::optional<torch::Tensor>& scale_b_opt,
    double alpha_b_d,
    const c10::optional<torch::Tensor>& bias_opt) {

    TORCH_CHECK(x_fp16.is_cuda() && s_x.is_cuda() && b_gu_fp8.is_cuda(),
                "x_fp16, s_x, and b_gu_fp8 must be CUDA tensors");
    TORCH_CHECK(x_fp16.scalar_type() == at::kHalf && x_fp16.dim() == 2 && x_fp16.is_contiguous(),
                "x_fp16 must be 2D contiguous CUDA float16 [M, K]");
    bool is_b_e5m2 = false;
    TORCH_CHECK(is_fp8_type(b_gu_fp8.scalar_type(), is_b_e5m2) && b_gu_fp8.dim() == 2 && b_gu_fp8.is_contiguous(),
                "b_gu_fp8 must be 2D contiguous FP8 [2 * mlp, K]");
    TORCH_CHECK(s_x.scalar_type() == at::kFloat && s_x.is_contiguous(),
                "s_x must be contiguous CUDA float32");

    const int64_t M64 = x_fp16.size(0);
    const int64_t K64 = x_fp16.size(1);
    const int64_t N_gu = b_gu_fp8.size(0);
    TORCH_CHECK(b_gu_fp8.size(1) == K64 && (N_gu % 2) == 0 && N_gu >= 2,
                "b_gu_fp8 must have shape [2 * mlp, K]");
    const int64_t mlp64 = N_gu / 2;
    TORCH_CHECK(M64 >= 1 && M64 <= MAX_DIM && N_gu <= MAX_DIM && K64 >= 1 && K64 <= MAX_DIM,
                "M, 2*mlp, K must be within [1, 2^30]");
    TORCH_CHECK(s_x.numel() == M64, "s_x numel must equal M");

    const float* scale_b_ptr = nullptr;
    if (scale_b_opt.has_value() && scale_b_opt->defined()) {
        TORCH_CHECK(scale_b_opt->is_cuda() && scale_b_opt->is_contiguous() &&
                    scale_b_opt->scalar_type() == at::kFloat && scale_b_opt->numel() == N_gu,
                    "scale_b_opt must be contiguous CUDA float32 of length 2 * mlp");
        scale_b_ptr = scale_b_opt->data_ptr<float>();
    }
    const float* bias_ptr = nullptr;
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda() && bias_opt->is_contiguous() &&
                    bias_opt->scalar_type() == at::kFloat && bias_opt->numel() == N_gu,
                    "bias_opt must be contiguous CUDA float32 of length 2 * mlp");
        bias_ptr = bias_opt->data_ptr<float>();
    }

    c10::cuda::CUDAGuard device_guard(x_fp16.device());
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5), "requires SM 7.5 or newer");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();

    torch::Tensor b_fp16 = unpack_fp8_tensor_to_fp16(b_gu_fp8, is_b_e5m2, stream);
    auto c_gu_f32 = torch::empty({M64, N_gu}, x_fp16.options().dtype(at::kFloat));
    const float one = 1.0f;
    const float zero = 0.0f;
    TORCH_CHECK(
        cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(N_gu), static_cast<int>(M64), static_cast<int>(K64),
            &one,
            b_fp16.data_ptr<at::Half>(), CUDA_R_16F, static_cast<int>(K64),
            x_fp16.data_ptr<at::Half>(), CUDA_R_16F, static_cast<int>(K64),
            &zero,
            c_gu_f32.data_ptr<float>(), CUDA_R_32F, static_cast<int>(N_gu),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
        "cublasGemmEx failed in turing_fp8_gate_up_swiglu_pack_cublas_prepacked_x");

    auto out_fp16 = torch::empty({M64, mlp64}, x_fp16.options().dtype(at::kHalf));
    auto out_scales = torch::empty({M64}, x_fp16.options().dtype(at::kFloat));

    const float* c_ptr = c_gu_f32.data_ptr<float>();
    const float* sa_ptr = s_x.data_ptr<float>();
    half* out_ptr = reinterpret_cast<half*>(out_fp16.data_ptr<at::Half>());
    float* sout_ptr = out_scales.data_ptr<float>();
    const float alpha_b = static_cast<float>(alpha_b_d);

    const bool aligned8 = ((mlp64 % 8) == 0) &&
                          ((reinterpret_cast<uintptr_t>(c_ptr) % 16u) == 0u) &&
                          ((scale_b_ptr == nullptr) || ((reinterpret_cast<uintptr_t>(scale_b_ptr) % 16u) == 0u)) &&
                          ((reinterpret_cast<uintptr_t>(out_ptr) % 16u) == 0u);

    if (aligned8 && mlp64 <= 4096) {
        fp8_rescale_swiglu_rowscale_pack_reg_kernel<256, 2><<<static_cast<unsigned int>(M64), 256, 0, stream>>>(
            c_ptr, sa_ptr, scale_b_ptr, bias_ptr, out_ptr, sout_ptr, M64, mlp64, alpha_b);
    } else if (aligned8 && mlp64 <= 16384) {
        fp8_rescale_swiglu_rowscale_pack_reg_kernel<512, 4><<<static_cast<unsigned int>(M64), 512, 0, stream>>>(
            c_ptr, sa_ptr, scale_b_ptr, bias_ptr, out_ptr, sout_ptr, M64, mlp64, alpha_b);
    } else {
        fp8_rescale_swiglu_rowscale_pack_stream_kernel<<<static_cast<unsigned int>(M64), 256, 0, stream>>>(
            c_ptr, sa_ptr, scale_b_ptr, bias_ptr, out_ptr, sout_ptr, M64, mlp64, alpha_b);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_fp16, out_scales};
}

// ===========================================================================
// Pass #4B: Native SM 7.5 MXFP8 GEMM + Zero-Sync Top-K Grouped FP8/MXFP8 MoE
// ===========================================================================

namespace {

__device__ __forceinline__ float decode_ue8m0(uint8_t raw) {
    uint32_t bits = (raw == 0u)
        ? 0x00400000u  // 2^-127 exact IEEE FP32 subnormal per OCP MX v1.0
        : ((raw == 255u) ? 0x7FC00000u : (static_cast<uint32_t>(raw) << 23));
    return __uint_as_float(bits);
}

__device__ __forceinline__ int compute_act_shift_f32(float max_abs) {
    if (!(max_abs > 0.0f)) {
        return 0;
    }
    uint32_t bits = __float_as_uint(max_abs);
    int biased = static_cast<int>((bits >> 23) & 0xFFu);
    if (biased == 255) {
        return 0;
    }
    int e_unbiased = (biased == 0) ? -126 : (biased - 127);
    if (e_unbiased >= -14 && e_unbiased <= 14) {
        return 0;
    }
    int shift = e_unbiased - 14;
    return shift < -126 ? -126 : (shift > 126 ? 126 : shift);
}

__device__ __forceinline__ uint4 load_fp8_row_vec16(
    const uint8_t* row_ptr, int col, int max_cols, bool aligned16) {
    uint4 v{0u, 0u, 0u, 0u};
    if (col < max_cols) {
        if (aligned16 && (col + 16 <= max_cols)) {
            v = __ldg(reinterpret_cast<const uint4*>(row_ptr + col));
        } else {
            uint8_t* dst = reinterpret_cast<uint8_t*>(&v);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                dst[i] = (col + i < max_cols) ? __ldg(row_ptr + col + i) : 0u;
            }
        }
    }
    return v;
}

__device__ __forceinline__ float dot_fp8x16_with_f32(
    const uint4& raw16,
    bool is_e5m2,
    const float4& x0,
    const float4& x1,
    const float4& x2,
    const float4& x3) {
    uint4 lo, hi;
    unpack_fp8x16_to_fp16x16(raw16, is_e5m2, lo, hi);
    float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&lo.x));
    float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&lo.y));
    float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&lo.z));
    float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&lo.w));
    float2 w4 = __half22float2(*reinterpret_cast<const __half2*>(&hi.x));
    float2 w5 = __half22float2(*reinterpret_cast<const __half2*>(&hi.y));
    float2 w6 = __half22float2(*reinterpret_cast<const __half2*>(&hi.z));
    float2 w7 = __half22float2(*reinterpret_cast<const __half2*>(&hi.w));

    float s0 = fmaf(w0.x, x0.x, w0.y * x0.y);
    float s1 = fmaf(w1.x, x0.z, w1.y * x0.w);
    float s2 = fmaf(w2.x, x1.x, w2.y * x1.y);
    float s3 = fmaf(w3.x, x1.z, w3.y * x1.w);
    float s4 = fmaf(w4.x, x2.x, w4.y * x2.y);
    float s5 = fmaf(w5.x, x2.z, w5.y * x2.w);
    float s6 = fmaf(w6.x, x3.x, w6.y * x3.y);
    float s7 = fmaf(w7.x, x3.z, w7.y * x3.w);
    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
}

__device__ __forceinline__ void store_scalar_out(
    void* out_ptr, int out_dtype_code, size_t idx, float val) {
    if (out_dtype_code == OUT_FP32_CODE) {
        static_cast<float*>(out_ptr)[idx] = val;
    } else if (out_dtype_code == OUT_BF16_CODE) {
        static_cast<__nv_bfloat16*>(out_ptr)[idx] = __float2bfloat16_rn(val);
    } else {
        static_cast<half*>(out_ptr)[idx] = __float2half_rn(val);
    }
}

__device__ __forceinline__ float load_act16_elem_f32(
    const uint16_t* ptr, size_t idx, int a_mode) {
    uint16_t raw = __ldg(ptr + idx);
    if (a_mode == A_BF16) {
        return bf16_bits_to_f32(raw);
    }
    return __half2float(*reinterpret_cast<const half*>(&raw));
}

__device__ __forceinline__ void load_act16_vec8_to_smem_f32(
    const uint16_t* row_ptr, int col, int max_cols, bool aligned8, int a_mode, float* dst_smem) {
    if (aligned8 && (col + 8 <= max_cols)) {
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(row_ptr + col));
        const uint16_t* u = reinterpret_cast<const uint16_t*>(&raw);
        float4 f0, f1;
        if (a_mode == A_BF16) {
            f0 = make_float4(bf16_bits_to_f32(u[0]), bf16_bits_to_f32(u[1]),
                             bf16_bits_to_f32(u[2]), bf16_bits_to_f32(u[3]));
            f1 = make_float4(bf16_bits_to_f32(u[4]), bf16_bits_to_f32(u[5]),
                             bf16_bits_to_f32(u[6]), bf16_bits_to_f32(u[7]));
        } else {
            __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
            __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
            __half2 h2 = *reinterpret_cast<const __half2*>(&raw.z);
            __half2 h3 = *reinterpret_cast<const __half2*>(&raw.w);
            f0 = make_float4(__low2float(h0), __high2float(h0), __low2float(h1), __high2float(h1));
            f1 = make_float4(__low2float(h2), __high2float(h2), __low2float(h3), __high2float(h3));
        }
        *reinterpret_cast<float4*>(dst_smem) = f0;
        *reinterpret_cast<float4*>(dst_smem + 4) = f1;
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst_smem[i] = (col + i < max_cols) ? load_act16_elem_f32(row_ptr, col + i, a_mode) : 0.0f;
        }
    }
}

__device__ __forceinline__ void load_act16_vec16_f32_fast(
    const uint16_t* row_ptr, int col, int a_mode,
    float4& x0, float4& x1, float4& x2, float4& x3) {
    uint4 r0 = __ldg(reinterpret_cast<const uint4*>(row_ptr + col));
    uint4 r1 = __ldg(reinterpret_cast<const uint4*>(row_ptr + col + 8));
    if (a_mode == A_BF16) {
        const uint16_t* u0 = reinterpret_cast<const uint16_t*>(&r0);
        const uint16_t* u1 = reinterpret_cast<const uint16_t*>(&r1);
        x0 = make_float4(bf16_bits_to_f32(u0[0]), bf16_bits_to_f32(u0[1]),
                         bf16_bits_to_f32(u0[2]), bf16_bits_to_f32(u0[3]));
        x1 = make_float4(bf16_bits_to_f32(u0[4]), bf16_bits_to_f32(u0[5]),
                         bf16_bits_to_f32(u0[6]), bf16_bits_to_f32(u0[7]));
        x2 = make_float4(bf16_bits_to_f32(u1[0]), bf16_bits_to_f32(u1[1]),
                         bf16_bits_to_f32(u1[2]), bf16_bits_to_f32(u1[3]));
        x3 = make_float4(bf16_bits_to_f32(u1[4]), bf16_bits_to_f32(u1[5]),
                         bf16_bits_to_f32(u1[6]), bf16_bits_to_f32(u1[7]));
    } else {
        __half2 h0 = *reinterpret_cast<const __half2*>(&r0.x);
        __half2 h1 = *reinterpret_cast<const __half2*>(&r0.y);
        __half2 h2 = *reinterpret_cast<const __half2*>(&r0.z);
        __half2 h3 = *reinterpret_cast<const __half2*>(&r0.w);
        __half2 h4 = *reinterpret_cast<const __half2*>(&r1.x);
        __half2 h5 = *reinterpret_cast<const __half2*>(&r1.y);
        __half2 h6 = *reinterpret_cast<const __half2*>(&r1.z);
        __half2 h7 = *reinterpret_cast<const __half2*>(&r1.w);
        x0 = make_float4(__low2float(h0), __high2float(h0), __low2float(h1), __high2float(h1));
        x1 = make_float4(__low2float(h2), __high2float(h2), __low2float(h3), __high2float(h3));
        x2 = make_float4(__low2float(h4), __high2float(h4), __low2float(h5), __high2float(h5));
        x3 = make_float4(__low2float(h6), __high2float(h6), __low2float(h7), __high2float(h7));
    }
}

__device__ __forceinline__ uint32_t load_u8_scale4(const uint8_t* row_ptr, int col, int max_cols) {
    if (col >= max_cols) {
        return 0x7F7F7F7Fu;
    }
    if (((reinterpret_cast<uintptr_t>(row_ptr + col) & 3u) == 0u) && (col + 4 <= max_cols)) {
        return __ldg(reinterpret_cast<const uint32_t*>(row_ptr + col));
    }
    uint32_t packed = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint8_t b = (col + i < max_cols) ? __ldg(row_ptr + col + i) : 127u;
        packed |= (static_cast<uint32_t>(b) << (i * 8));
    }
    return packed;
}

// ---------------------------------------------------------------------------
// 1. Standalone MXFP8 GEMV (M <= 8) + HMMA.1688.F32 Tensor Core GEMM (M=1..2^30)
// ---------------------------------------------------------------------------

template <int MAX_M, int A_MODE>
__global__ __launch_bounds__(64, (MAX_M == 1) ? 12 : 8) void sm75_mxfp8_gemv_kernel(
    const uint16_t* __restrict__ A_u16,
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ scale_e8m0,
    const float* __restrict__ bias_f32,
    void* __restrict__ C_or_ws,
    int M, int N, int K, int scale_stride,
    int k_per_split,
    bool is_b_e5m2,
    bool aligned_a,
    bool aligned_w,
    int out_dtype_code) {

    const int tid = threadIdx.x;
    const int sub_id = tid >> 3;    // 0..7 (8 output rows per CTA)
    const int sub_lane = tid & 7;   // 0..7 (8 lanes * 16B = 128B per step)
    const int n_out = static_cast<int>(blockIdx.x) * 8 + sub_id;
    const int split_id = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);

    const int k_start = split_id * k_per_split;
    const int k_end = min(K, k_start + k_per_split);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc[m] = 0.0f;
    }

    const uint8_t* w_row = (n_out < N) ? (W_u8 + static_cast<size_t>(n_out) * K) : nullptr;
    const uint8_t* s_row = (n_out < N) ? (scale_e8m0 + static_cast<size_t>(n_out) * scale_stride) : nullptr;

    if constexpr (MAX_M == 1) {
        // Zero-smem, zero-barrier L1-cached streaming path for M=1
        if (n_out < N) {
            if (aligned_a && aligned_w && ((k_start & 127) == 0) && (((k_end - k_start) & 127) == 0)) {
                #pragma unroll 4
                for (int kb = k_start; kb < k_end; kb += 128) {
                    const int k_abs = kb + sub_lane * 16;
                    float4 x0, x1, x2, x3;
                    load_act16_vec16_f32_fast(A_u16, k_abs, A_MODE, x0, x1, x2, x3);
                    const uint4 w_vec = __ldg(reinterpret_cast<const uint4*>(w_row + k_abs));
                    const float sb = decode_ue8m0(__ldg(s_row + (k_abs >> 5)));
                    acc[0] = fmaf(dot_fp8x16_with_f32(w_vec, is_b_e5m2, x0, x1, x2, x3), sb, acc[0]);
                }
            } else {
                for (int k_abs = k_start + sub_lane * 16; k_abs < k_end; k_abs += 128) {
                    float xv[16];
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        xv[i] = (k_abs + i < k_end) ? load_act16_elem_f32(A_u16, k_abs + i, A_MODE) : 0.0f;
                    }
                    const float4 x0 = make_float4(xv[0], xv[1], xv[2], xv[3]);
                    const float4 x1 = make_float4(xv[4], xv[5], xv[6], xv[7]);
                    const float4 x2 = make_float4(xv[8], xv[9], xv[10], xv[11]);
                    const float4 x3 = make_float4(xv[12], xv[13], xv[14], xv[15]);
                    const uint4 w_vec = load_fp8_row_vec16(w_row, k_abs, k_end, aligned_w);
                    const float sb = decode_ue8m0(__ldg(s_row + (k_abs >> 5)));
                    acc[0] = fmaf(dot_fp8x16_with_f32(w_vec, is_b_e5m2, x0, x1, x2, x3), sb, acc[0]);
                }
            }
        }
    } else {
        constexpr int CHUNK_K = (MAX_M <= 4) ? 512 : 256;
        __shared__ float smem_a[MAX_M][CHUNK_K];

        for (int k_chunk = k_start; k_chunk < k_end; k_chunk += CHUNK_K) {
            const int chunk_len = min(CHUNK_K, k_end - k_chunk);
            const int chunk_pad = (chunk_len + 127) & ~127;

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const uint16_t* a_row = A_u16 + static_cast<size_t>(m) * K + k_chunk;
                    for (int c = tid * 8; c < chunk_pad; c += 64 * 8) {
                        load_act16_vec8_to_smem_f32(a_row, c, chunk_len, aligned_a, A_MODE, &smem_a[m][c]);
                    }
                }
            }
            __syncthreads();

            if (n_out < N) {
                for (int kc = sub_lane * 16; kc < chunk_pad; kc += 128) {
                    const int k_abs = k_chunk + kc;
                    uint4 w_vec{0u, 0u, 0u, 0u};
                    float sb = 0.0f;
                    if (k_abs < k_end) {
                        w_vec = load_fp8_row_vec16(w_row, k_abs, k_end, aligned_w);
                        sb = decode_ue8m0(__ldg(s_row + (k_abs >> 5)));
                    }
                    uint4 lo, hi;
                    unpack_fp8x16_to_fp16x16(w_vec, is_b_e5m2, lo, hi);
                    float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&lo.x));
                    float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&lo.y));
                    float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&lo.z));
                    float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&lo.w));
                    float2 w4 = __half22float2(*reinterpret_cast<const __half2*>(&hi.x));
                    float2 w5 = __half22float2(*reinterpret_cast<const __half2*>(&hi.y));
                    float2 w6 = __half22float2(*reinterpret_cast<const __half2*>(&hi.z));
                    float2 w7 = __half22float2(*reinterpret_cast<const __half2*>(&hi.w));

                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            const float4 x0 = *reinterpret_cast<const float4*>(&smem_a[m][kc]);
                            const float4 x1 = *reinterpret_cast<const float4*>(&smem_a[m][kc + 4]);
                            const float4 x2 = *reinterpret_cast<const float4*>(&smem_a[m][kc + 8]);
                            const float4 x3 = *reinterpret_cast<const float4*>(&smem_a[m][kc + 12]);
                            float s0 = fmaf(w0.x, x0.x, w0.y * x0.y);
                            float s1 = fmaf(w1.x, x0.z, w1.y * x0.w);
                            float s2 = fmaf(w2.x, x1.x, w2.y * x1.y);
                            float s3 = fmaf(w3.x, x1.z, w3.y * x1.w);
                            float s4 = fmaf(w4.x, x2.x, w4.y * x2.y);
                            float s5 = fmaf(w5.x, x2.z, w5.y * x2.w);
                            float s6 = fmaf(w6.x, x3.x, w6.y * x3.y);
                            float s7 = fmaf(w7.x, x3.z, w7.y * x3.w);
                            float dot16 = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
                            acc[m] = fmaf(dot16, sb, acc[m]);
                        }
                    }
                }
            }
            if (k_chunk + CHUNK_K < k_end) {
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        #pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) {
            acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], mask);
        }
    }

    if (sub_lane == 0 && n_out < N) {
        if (split_k > 1) {
            float* ws = static_cast<float*>(C_or_ws) + static_cast<size_t>(split_id) * M * N;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    ws[static_cast<size_t>(m) * N + n_out] = acc[m];
                }
            }
        } else {
            const float b_val = (bias_f32 != nullptr) ? __ldg(bias_f32 + n_out) : 0.0f;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    store_scalar_out(C_or_ws, out_dtype_code, static_cast<size_t>(m) * N + n_out, acc[m] + b_val);
                }
            }
        }
    }
}

template <
    int BM, int BN, int WM, int WN, int THREADS, int MIN_BLOCKS,
    int A_MODE>
__global__ __launch_bounds__(THREADS, MIN_BLOCKS) void sm75_mxfp8_tc_kernel(
    const uint16_t* __restrict__ A_u16,
    const uint8_t* __restrict__ B_u8,
    const uint8_t* __restrict__ scale_e8m0,
    const float* __restrict__ bias_f32,
    void* __restrict__ C_or_workspace,
    int M, int N, int K, int scale_stride,
    int grid_m, int grid_n,
    int kt_per_split,
    bool is_b_e5m2,
    bool aligned_a,
    bool aligned_b,
    int out_dtype_code) {

    constexpr int WARPS_M = BM / WM;
    constexpr int WARPS_N = BN / WN;
    static_assert(WARPS_M * WARPS_N == THREADS / 32, "Warp decomposition must cover full CTA tile");
    static_assert(BN <= THREADS, "BN must be <= THREADS for single-register scale_e8m0 prefetch");
    constexpr int M_TILES = WM / 16;
    constexpr int N_SUB16 = WN / 16;

    constexpr int A16_ROWS_PER_PASS = THREADS / 4;
    constexpr int A_PASSES = (BM + A16_ROWS_PER_PASS - 1) / A16_ROWS_PER_PASS;
    constexpr int B_ACTIVE_BYTES = BN * BK;
    constexpr int B_PASSES = (B_ACTIVE_BYTES + THREADS * 16 - 1) / (THREADS * 16);
    constexpr int B_NT_ROWS_PER_PASS = THREADS / 2;

    extern __shared__ char smem_raw[];
    half* smem_A = reinterpret_cast<half*>(smem_raw);
    half* smem_B = smem_A + 2 * BM * BK;
    float* smem_sB = reinterpret_cast<float*>(smem_B + 2 * BN * BK);
    float* smem_sA = smem_sB + 2 * BN;
    uint8_t* smem_u8_sB = reinterpret_cast<uint8_t*>(
        smem_sA + ((A_MODE == A_BF16) ? (2 * BM) : 0));

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id / WARPS_N) * WM;
    const int warp_n = (warp_id % WARPS_N) * WN;

    const int pid = blockIdx.x;
    const int split_id = blockIdx.y;
    const int split_k = gridDim.y;

    constexpr int GROUP_M = 8;
    const int num_pid_in_group = GROUP_M * grid_n;
    const int group_id_cta = pid / num_pid_in_group;
    const int first_pid_m = group_id_cta * GROUP_M;
    const int group_size_m = min(grid_m - first_pid_m, GROUP_M);
    const int cta_m = (first_pid_m + (pid % group_size_m)) * BM;
    const int cta_n = ((pid % num_pid_in_group) / group_size_m) * BN;

    float acc[M_TILES][N_SUB16 * 2][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N_SUB16 * 2; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const int num_k_tiles = (K + BK - 1) / BK;
    const int kt_start = split_id * kt_per_split;
    const int kt_end = min(num_k_tiles, kt_start + kt_per_split);

    Bf16Vec8 ldg_a[A_PASSES];
    uint4 ldg_b[B_PASSES];

    constexpr int SB_RPP = THREADS / 4;
    constexpr int SB_PASSES = (BN + SB_RPP - 1) / SB_RPP;
    auto refresh_u8_sB = [&](int kt_group_base) {
        const int t4 = tid & 3;
        #pragma unroll
        for (int p = 0; p < SB_PASSES; ++p) {
            int r = p * SB_RPP + (tid >> 2);
            if (BN >= SB_RPP || r < BN) {
                uint32_t s4 = ((cta_n + r) < N)
                    ? load_u8_scale4(
                          scale_e8m0 + static_cast<size_t>(cta_n + r) * scale_stride,
                          kt_group_base + t4 * 4,
                          scale_stride)
                    : 0x7F7F7F7Fu;
                *reinterpret_cast<uint32_t*>(smem_u8_sB + r * 16 + t4 * 4) = s4;
            }
        }
    };

    auto issue_loads = [&](int kt) {
        const int k_base = kt * BK;
        const int col_a = (tid & 3) * 8;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * A16_ROWS_PER_PASS + (tid >> 2);
            if (BM >= A16_ROWS_PER_PASS || row_a < BM) {
                ldg_a[p] = load_u16_vec8(A_u16, cta_m + row_a, k_base + col_a, M, K, aligned_a);
            }
        }
        const int col_b = (tid & 1) * 16;
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            int row_b = p * B_NT_ROWS_PER_PASS + (tid >> 1);
            if (BN >= B_NT_ROWS_PER_PASS || row_b < BN) {
                ldg_b[p] = load_fp8_vec16(B_u8, cta_n + row_b, k_base + col_b, N, K, aligned_b);
            }
        }
    };

    auto commit_stage = [&](int stage, int kt) {
        half* sA_ptr = smem_A + stage * BM * BK;
        half* sB_ptr = smem_B + stage * BN * BK;
        float* sB_sc_ptr = smem_sB + stage * BN;

        const int col_a = (tid & 3) * 8;
        if constexpr (A_MODE == A_FP16) {
            #pragma unroll
            for (int p = 0; p < A_PASSES; ++p) {
                int row_a = p * A16_ROWS_PER_PASS + (tid >> 2);
                if (BM >= A16_ROWS_PER_PASS || row_a < BM) {
                    *reinterpret_cast<uint4*>(sA_ptr + swiz32_offset(row_a, col_a)) =
                        *reinterpret_cast<const uint4*>(&ldg_a[p]);
                }
            }
        } else {
            float* sA_sc_ptr = smem_sA + stage * BM;
            #pragma unroll
            for (int p = 0; p < A_PASSES; ++p) {
                int row_a = p * A16_ROWS_PER_PASS + (tid >> 2);
                if (BM >= A16_ROWS_PER_PASS || row_a < BM) {
                    uint16_t m = vec8_max_abs(ldg_a[p]);
                    m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
                    m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
                    int shift = compute_vec_shift(m);
                    float inv_s = exp2_clamped(-shift);
                    uint4 packed = convert_bf16_vec8_scaled(ldg_a[p], inv_s);
                    *reinterpret_cast<uint4*>(sA_ptr + swiz32_offset(row_a, col_a)) = packed;
                    if ((tid & 3) == 0) {
                        sA_sc_ptr[row_a] = ((cta_m + row_a) < M) ? exp2_clamped(shift) : 0.0f;
                    }
                }
            }
        }

        const int col_b = (tid & 1) * 16;
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            int row_b = p * B_NT_ROWS_PER_PASS + (tid >> 1);
            if (BN >= B_NT_ROWS_PER_PASS || row_b < BN) {
                uint4 lo, hi;
                unpack_fp8x16_to_fp16x16(ldg_b[p], is_b_e5m2, lo, hi);
                *reinterpret_cast<uint4*>(sB_ptr + swiz32_offset(row_b, col_b)) = lo;
                *reinterpret_cast<uint4*>(sB_ptr + swiz32_offset(row_b, col_b + 8)) = hi;
            }
        }
        if (tid < BN) {
            sB_sc_ptr[tid] = ((cta_n + tid) < N) ? decode_ue8m0(smem_u8_sB[tid * 16 + (kt & 15)]) : 0.0f;
        }
    };

    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int lane16 = lane & 15;

    if (kt_start < kt_end) {
        refresh_u8_sB(kt_start & ~15);
        issue_loads(kt_start);
        __syncthreads();
        commit_stage(0, kt_start);
        __syncthreads();

        for (int kt = kt_start; kt < kt_end; ++kt) {
            const int cur_stage = (kt - kt_start) & 1;
            if (kt + 1 < kt_end) {
                issue_loads(kt + 1);
            }

            const half* sA_cur = smem_A + cur_stage * BM * BK;
            const half* sB_cur = smem_B + cur_stage * BN * BK;
            const float* sB_sc_cur = smem_sB + cur_stage * BN;

            float sa_step[M_TILES][2];
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                if constexpr (A_MODE == A_BF16) {
                    const float* sA_sc_cur = smem_sA + cur_stage * BM;
                    sa_step[mi][0] = sA_sc_cur[warp_m + mi * 16 + group_id];
                    sa_step[mi][1] = sA_sc_cur[warp_m + mi * 16 + group_id + 8];
                } else {
                    sa_step[mi][0] = 1.0f;
                    sa_step[mi][1] = 1.0f;
                }
            }

            #pragma unroll
            for (int nsg = 0; nsg < N_SUB16; ++nsg) {
                float tmp[M_TILES][2][4];
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint32_t a_frag[M_TILES][2];
                    if constexpr (M_TILES == 1) {
                        ldmatrix_x2(a_frag[0], sA_cur + swiz32_offset(warp_m + lane16, kk * 8));
                    } else {
                        #pragma unroll
                        for (int mg = 0; mg < M_TILES / 2; ++mg) {
                            uint32_t r[4];
                            ldmatrix_x4(r, sA_cur + swiz32_offset(warp_m + mg * 32 + lane, kk * 8));
                            a_frag[mg * 2 + 0][0] = r[0];
                            a_frag[mg * 2 + 0][1] = r[1];
                            a_frag[mg * 2 + 1][0] = r[2];
                            a_frag[mg * 2 + 1][1] = r[3];
                        }
                    }

                    uint32_t b_frag[2];
                    ldmatrix_x2(b_frag, sB_cur + swiz32_offset(warp_n + nsg * 16 + lane16, kk * 8));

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
                    const float2 sb_pair = *reinterpret_cast<const float2*>(
                        sB_sc_cur + warp_n + nsg * 16 + ni * 8 + tid_in_grp * 2);
                    #pragma unroll
                    for (int mi = 0; mi < M_TILES; ++mi) {
                        acc[mi][nsg * 2 + ni][0] = fmaf(tmp[mi][ni][0] * sa_step[mi][0], sb_pair.x, acc[mi][nsg * 2 + ni][0]);
                        acc[mi][nsg * 2 + ni][1] = fmaf(tmp[mi][ni][1] * sa_step[mi][0], sb_pair.y, acc[mi][nsg * 2 + ni][1]);
                        acc[mi][nsg * 2 + ni][2] = fmaf(tmp[mi][ni][2] * sa_step[mi][1], sb_pair.x, acc[mi][nsg * 2 + ni][2]);
                        acc[mi][nsg * 2 + ni][3] = fmaf(tmp[mi][ni][3] * sa_step[mi][1], sb_pair.y, acc[mi][nsg * 2 + ni][3]);
                    }
                }
            }

            if (kt + 1 < kt_end) {
                if (((kt + 1) & 15) == 0) {
                    refresh_u8_sB(kt + 1);
                    __syncthreads();
                }
                commit_stage(cur_stage ^ 1, kt + 1);
                __syncthreads();
            }
        }
    }

    if (split_k > 1) {
        float* ws = static_cast<float*>(C_or_workspace) + static_cast<size_t>(split_id) * M * N;
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            int out_r0 = cta_m + warp_m + mi * 16 + group_id;
            int out_r1 = out_r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < N_SUB16 * 2; ++ni) {
                int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
                store_output_pair(ws, nullptr, OUT_FP32_CODE, out_r0, out_c0, M, N, acc[mi][ni][0], acc[mi][ni][1]);
                store_output_pair(ws, nullptr, OUT_FP32_CODE, out_r1, out_c0, M, N, acc[mi][ni][2], acc[mi][ni][3]);
            }
        }
        return;
    }

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        int out_r0 = cta_m + warp_m + mi * 16 + group_id;
        int out_r1 = out_r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < N_SUB16 * 2; ++ni) {
            int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
            float b0 = (bias_f32 != nullptr && out_c0 < N) ? __ldg(bias_f32 + out_c0) : 0.0f;
            float b1 = (bias_f32 != nullptr && out_c0 + 1 < N) ? __ldg(bias_f32 + out_c0 + 1) : 0.0f;
            store_output_pair(C_or_workspace, nullptr, out_dtype_code, out_r0, out_c0, M, N, acc[mi][ni][0] + b0, acc[mi][ni][1] + b1);
            store_output_pair(C_or_workspace, nullptr, out_dtype_code, out_r1, out_c0, M, N, acc[mi][ni][2] + b0, acc[mi][ni][3] + b1);
        }
    }
}

template <
    int BM, int BN, int WM, int WN, int THREADS, int MIN_BLOCKS,
    int A_MODE>
void launch_mxfp8_tc_config(
    const uint16_t* A_u16,
    const uint8_t* B_u8,
    const uint8_t* scale_e8m0,
    const float* bias_f32,
    void* C_out,
    int M, int N, int K, int scale_stride,
    bool is_b_e5m2,
    bool aligned_a,
    bool aligned_b,
    int out_dtype_code,
    const torch::TensorOptions& f32_opts,
    cudaStream_t stream) {

    constexpr size_t smem_bytes =
        sizeof(half) * (2 * BM * BK + 2 * BN * BK) +
        sizeof(float) * (2 * BN) +
        ((A_MODE == A_BF16) ? sizeof(float) * (2 * BM) : 0) +
        static_cast<size_t>(BN * 16);

    auto kernel = sm75_mxfp8_tc_kernel<BM, BN, WM, WN, THREADS, MIN_BLOCKS, A_MODE>;

    int grid_m = (M + BM - 1) / BM;
    int grid_n = (N + BN - 1) / BN;
    int64_t num_ctas64 = static_cast<int64_t>(grid_m) * grid_n;
    TORCH_CHECK(num_ctas64 <= 2147483647LL, "mxfp8_tc CTA grid exceeds CUDA maxGridSize.x");
    int num_ctas = static_cast<int>(num_ctas64);
    int num_k_tiles = (K + BK - 1) / BK;

    int split_k = 1;
    if (M <= 64 && num_ctas < 144 && num_k_tiles >= 8) {
        int target = (216 + num_ctas - 1) / num_ctas;
        target = std::min(target, 8);
        target = std::min(target, num_k_tiles / 4);
        if (target >= 2) {
            split_k = target;
        }
    }

    int kt_per_split = num_k_tiles;
    if (split_k > 1) {
        kt_per_split = (num_k_tiles + split_k - 1) / split_k;
        kt_per_split = ((kt_per_split + 1) & ~1);
        split_k = (num_k_tiles + kt_per_split - 1) / kt_per_split;
    }

    if (split_k == 1) {
        dim3 grid(static_cast<unsigned int>(num_ctas), 1);
        kernel<<<grid, THREADS, smem_bytes, stream>>>(
            A_u16, B_u8, scale_e8m0, bias_f32, C_out,
            M, N, K, scale_stride, grid_m, grid_n, kt_per_split,
            is_b_e5m2, aligned_a, aligned_b, out_dtype_code);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        auto ws = torch::empty(
            {static_cast<int64_t>(split_k), static_cast<int64_t>(M), static_cast<int64_t>(N)}, f32_opts);
        dim3 grid(static_cast<unsigned int>(num_ctas), static_cast<unsigned int>(split_k));
        kernel<<<grid, THREADS, smem_bytes, stream>>>(
            A_u16, B_u8, scale_e8m0, bias_f32, ws.data_ptr<float>(),
            M, N, K, scale_stride, grid_m, grid_n, kt_per_split,
            is_b_e5m2, aligned_a, aligned_b, out_dtype_code);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        size_t total = static_cast<size_t>(M) * N;
        unsigned int rblocks = static_cast<unsigned int>((total + 255) / 256);
        reduce_splitk_epilogue_kernel<<<rblocks, 256, 0, stream>>>(
            ws.data_ptr<float>(), nullptr, nullptr, bias_f32, C_out,
            M, N, split_k, 1.0f, 1.0f, false, out_dtype_code, nullptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

template <int A_MODE>
void dispatch_mxfp8_tc(
    const uint16_t* A_u16,
    const uint8_t* B_u8,
    const uint8_t* scale_e8m0,
    const float* bias_f32,
    void* C_out,
    int M, int N, int K, int scale_stride,
    bool is_b_e5m2,
    bool aligned_a,
    bool aligned_b,
    int out_dtype_code,
    const torch::TensorOptions& f32_opts,
    cudaStream_t stream) {

    if (M <= 16) {
        launch_mxfp8_tc_config<16, 64, 16, 16, 128, 4, A_MODE>(
            A_u16, B_u8, scale_e8m0, bias_f32, C_out,
            M, N, K, scale_stride, is_b_e5m2, aligned_a, aligned_b, out_dtype_code, f32_opts, stream);
    } else if (M <= 64) {
        launch_mxfp8_tc_config<64, 64, 32, 32, 128, 2, A_MODE>(
            A_u16, B_u8, scale_e8m0, bias_f32, C_out,
            M, N, K, scale_stride, is_b_e5m2, aligned_a, aligned_b, out_dtype_code, f32_opts, stream);
    } else {
        launch_mxfp8_tc_config<64, 128, 32, 32, 256, 2, A_MODE>(
            A_u16, B_u8, scale_e8m0, bias_f32, C_out,
            M, N, K, scale_stride, is_b_e5m2, aligned_a, aligned_b, out_dtype_code, f32_opts, stream);
    }
}

template <int A_MODE>
void launch_mxfp8_gemv(
    const uint16_t* A_u16,
    const uint8_t* W_u8,
    const uint8_t* scale_e8m0,
    const float* bias_f32,
    void* C_out,
    int M, int N, int K, int scale_stride,
    bool is_b_e5m2,
    bool aligned_a,
    bool aligned_w,
    int out_dtype_code,
    const torch::TensorOptions& f32_opts,
    cudaStream_t stream) {

    const int grid_n = (N + 7) / 8;
    int split_k = 1;
    if (grid_n < 256 && K >= 512) {
        int num_blocks128 = (K + 127) / 128;
        int target = (512 + grid_n - 1) / grid_n;
        target = std::min(target, 8);
        target = std::min(target, num_blocks128 / 2);
        if (target >= 2) {
            split_k = target;
        }
    }
    int k_per_split = K;
    if (split_k > 1) {
        int blocks_per_split = ((K + 127) / 128 + split_k - 1) / split_k;
        k_per_split = blocks_per_split * 128;
        split_k = (K + k_per_split - 1) / k_per_split;
    }

    dim3 grid(static_cast<unsigned int>(grid_n), static_cast<unsigned int>(split_k));
    torch::Tensor ws;
    void* dst = C_out;
    if (split_k > 1) {
        ws = torch::empty({static_cast<int64_t>(split_k), static_cast<int64_t>(M), static_cast<int64_t>(N)}, f32_opts);
        dst = ws.data_ptr<float>();
    }

    if (M == 1) {
        sm75_mxfp8_gemv_kernel<1, A_MODE><<<grid, 64, 0, stream>>>(
            A_u16, W_u8, scale_e8m0, bias_f32, dst,
            M, N, K, scale_stride, k_per_split, is_b_e5m2, aligned_a, aligned_w, out_dtype_code);
    } else if (M <= 4) {
        sm75_mxfp8_gemv_kernel<4, A_MODE><<<grid, 64, 0, stream>>>(
            A_u16, W_u8, scale_e8m0, bias_f32, dst,
            M, N, K, scale_stride, k_per_split, is_b_e5m2, aligned_a, aligned_w, out_dtype_code);
    } else {
        sm75_mxfp8_gemv_kernel<8, A_MODE><<<grid, 64, 0, stream>>>(
            A_u16, W_u8, scale_e8m0, bias_f32, dst,
            M, N, K, scale_stride, k_per_split, is_b_e5m2, aligned_a, aligned_w, out_dtype_code);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (split_k > 1) {
        size_t total = static_cast<size_t>(M) * N;
        unsigned int rblocks = static_cast<unsigned int>((total + 255) / 256);
        reduce_splitk_epilogue_kernel<<<rblocks, 256, 0, stream>>>(
            ws.data_ptr<float>(), nullptr, nullptr, bias_f32, C_out,
            M, N, split_k, 1.0f, 1.0f, false, out_dtype_code, nullptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

// ---------------------------------------------------------------------------
// 2. Zero-Sync Top-K Grouped FP8 / MXFP8 MoE (Regime 1 Decode & Regime 2 Prefill)
// ---------------------------------------------------------------------------

constexpr int W_DTYPE_FP16 = 0;
constexpr int W_DTYPE_BF16 = 1;
constexpr int W_DTYPE_FP32 = 2;

__device__ __forceinline__ int64_t read_topk_id(const void* ptr, bool is_i64, size_t idx) {
    if (is_i64) {
        return static_cast<int64_t>(__ldg(static_cast<const int64_t*>(ptr) + idx));
    }
    return static_cast<int64_t>(__ldg(static_cast<const int32_t*>(ptr) + idx));
}

__device__ __forceinline__ float read_topk_weight(const void* ptr, int w_dtype_code, size_t idx) {
    if (w_dtype_code == W_DTYPE_FP32) {
        return __ldg(static_cast<const float*>(ptr) + idx);
    }
    if (w_dtype_code == W_DTYPE_BF16) {
        return bf16_bits_to_f32(__ldg(static_cast<const uint16_t*>(ptr) + idx));
    }
    return __half2float(__ldg(static_cast<const half*>(ptr) + idx));
}

__device__ __forceinline__ float apply_moe_act_f32(
    float gate, float up, bool use_softcap, float gate_softcap, float up_softcap) {
    const float raw_gate = gate;
    if (use_softcap) {
        // Inkling2LoopSoftcappedSwiGLU: sigmoid sees raw gate; softcap bounds linear gate & up.
        if (gate_softcap > 0.0f) {
            gate = gate_softcap * tanhf(gate / gate_softcap);
        }
        if (up_softcap > 0.0f) {
            up = up_softcap * tanhf(up / up_softcap);
        }
    }
    const float sig = (raw_gate < -88.0f) ? 0.0f : (1.0f / (1.0f + expf(-raw_gate)));
    return gate * sig * up;
}

__global__ __launch_bounds__(256) void cast_f32_to_out_kernel(
    const float* __restrict__ in_f32,
    void* __restrict__ out_ptr,
    size_t total,
    int out_dtype_code) {
    const size_t pair_idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t idx0 = pair_idx * 2;
    if (idx0 >= total) {
        return;
    }
    if (idx0 + 1 < total) {
        float2 v = *reinterpret_cast<const float2*>(in_f32 + idx0);
        if (out_dtype_code == OUT_BF16_CODE) {
            *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(out_ptr) + idx0) =
                __floats2bfloat162_rn(v.x, v.y);
        } else if (out_dtype_code == OUT_FP16_CODE) {
            *reinterpret_cast<__half2*>(static_cast<half*>(out_ptr) + idx0) =
                __floats2half2_rn(v.x, v.y);
        } else {
            *reinterpret_cast<float2*>(static_cast<float*>(out_ptr) + idx0) = v;
        }
    } else {
        store_scalar_out(out_ptr, out_dtype_code, idx0, in_f32[idx0]);
    }
}

// Regime 1 (M <= 8) Kernel 1: 3D grid (grid_N_inter, top_k, M), 8-lane sub-warps (128B/step, 0 barriers, L1-cached x)
template <bool IS_MXFP8, int A_MODE, bool INTERLEAVED>
__global__ __launch_bounds__(64, 12) void moe_decode_w13_kernel(
    const uint16_t* __restrict__ x_u16,
    const uint8_t* __restrict__ w13_u8,
    const void* __restrict__ w13_scale,
    const void* __restrict__ topk_ids,
    float* __restrict__ h_f32,
    int E, int M, int top_k, int N_inter, int K,
    int scale_n_blocks, int scale_k_stride,
    bool ids_is_i64,
    bool use_softcap, float gate_softcap, float up_softcap,
    bool aligned_x, bool aligned_w13) {

    const int n_base = static_cast<int>(blockIdx.x) * 8;
    const int slot = static_cast<int>(blockIdx.y);
    const int m = static_cast<int>(blockIdx.z);

    const int64_t e = read_topk_id(topk_ids, ids_is_i64, static_cast<size_t>(m) * top_k + slot);
    if (e < 0 || e >= E) {
        return;
    }

    const int tid = threadIdx.x;
    const int sub_id = tid >> 3;    // 0..7
    const int sub_lane = tid & 7;   // 0..7
    const int n_out = n_base + sub_id;
    const int n_w13 = 2 * N_inter;

    const int row_g = INTERLEAVED ? (2 * n_out) : n_out;
    const int row_u = INTERLEAVED ? (2 * n_out + 1) : (N_inter + n_out);

    const uint8_t* w_e = w13_u8 + static_cast<size_t>(e) * n_w13 * K;
    const uint16_t* x_row = x_u16 + static_cast<size_t>(m) * K;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if (n_out < N_inter) {
        const uint8_t* wg_row = w_e + static_cast<size_t>(row_g) * K;
        const uint8_t* wu_row = w_e + static_cast<size_t>(row_u) * K;

        if (aligned_x && aligned_w13 && ((K & 127) == 0)) {
            #pragma unroll 2
            for (int kb = 0; kb < K; kb += 128) {
                const int k_abs = kb + sub_lane * 16;
                float4 x0, x1, x2, x3;
                load_act16_vec16_f32_fast(x_row, k_abs, A_MODE, x0, x1, x2, x3);
                const uint4 wg = __ldg(reinterpret_cast<const uint4*>(wg_row + k_abs));
                const uint4 wu = __ldg(reinterpret_cast<const uint4*>(wu_row + k_abs));

                float sg, su;
                if constexpr (IS_MXFP8) {
                    const uint8_t* s_e = static_cast<const uint8_t*>(w13_scale) +
                                         static_cast<size_t>(e) * n_w13 * scale_k_stride;
                    const int sb_idx = k_abs >> 5;
                    sg = decode_ue8m0(__ldg(s_e + static_cast<size_t>(row_g) * scale_k_stride + sb_idx));
                    su = decode_ue8m0(__ldg(s_e + static_cast<size_t>(row_u) * scale_k_stride + sb_idx));
                } else {
                    const float* s_e = static_cast<const float*>(w13_scale) +
                                       static_cast<size_t>(e) * scale_n_blocks * scale_k_stride;
                    const int kb_idx = k_abs >> 7;
                    sg = __ldg(s_e + static_cast<size_t>(row_g >> 7) * scale_k_stride + kb_idx);
                    su = __ldg(s_e + static_cast<size_t>(row_u >> 7) * scale_k_stride + kb_idx);
                }

                acc_g = fmaf(dot_fp8x16_with_f32(wg, false, x0, x1, x2, x3), sg, acc_g);
                acc_u = fmaf(dot_fp8x16_with_f32(wu, false, x0, x1, x2, x3), su, acc_u);
            }
        } else {
            for (int k_abs = sub_lane * 16; k_abs < K; k_abs += 128) {
                float xv[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    xv[i] = (k_abs + i < K) ? load_act16_elem_f32(x_row, k_abs + i, A_MODE) : 0.0f;
                }
                const float4 x0 = make_float4(xv[0], xv[1], xv[2], xv[3]);
                const float4 x1 = make_float4(xv[4], xv[5], xv[6], xv[7]);
                const float4 x2 = make_float4(xv[8], xv[9], xv[10], xv[11]);
                const float4 x3 = make_float4(xv[12], xv[13], xv[14], xv[15]);

                const uint4 wg = load_fp8_row_vec16(wg_row, k_abs, K, aligned_w13);
                const uint4 wu = load_fp8_row_vec16(wu_row, k_abs, K, aligned_w13);

                float sg, su;
                if constexpr (IS_MXFP8) {
                    const uint8_t* s_e = static_cast<const uint8_t*>(w13_scale) +
                                         static_cast<size_t>(e) * n_w13 * scale_k_stride;
                    const int sb_idx = k_abs >> 5;
                    sg = decode_ue8m0(__ldg(s_e + static_cast<size_t>(row_g) * scale_k_stride + sb_idx));
                    su = decode_ue8m0(__ldg(s_e + static_cast<size_t>(row_u) * scale_k_stride + sb_idx));
                } else {
                    const float* s_e = static_cast<const float*>(w13_scale) +
                                       static_cast<size_t>(e) * scale_n_blocks * scale_k_stride;
                    const int kb_idx = k_abs >> 7;
                    sg = __ldg(s_e + static_cast<size_t>(row_g >> 7) * scale_k_stride + kb_idx);
                    su = __ldg(s_e + static_cast<size_t>(row_u >> 7) * scale_k_stride + kb_idx);
                }

                acc_g = fmaf(dot_fp8x16_with_f32(wg, false, x0, x1, x2, x3), sg, acc_g);
                acc_u = fmaf(dot_fp8x16_with_f32(wu, false, x0, x1, x2, x3), su, acc_u);
            }
        }
    }

    #pragma unroll
    for (int mask = 4; mask >= 1; mask >>= 1) {
        acc_g += __shfl_xor_sync(0xffffffffu, acc_g, mask);
        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, mask);
    }

    if (sub_lane == 0 && n_out < N_inter) {
        h_f32[(static_cast<size_t>(m) * top_k + slot) * N_inter + n_out] =
            apply_moe_act_f32(acc_g, acc_u, use_softcap, gate_softcap, up_softcap);
    }
}

// Regime 1 Kernel 2 Variant B: Parallel-warp deterministic CTA reduction across top_k (2 total launches, 0 memset, 0 atomics!)
template <bool IS_MXFP8>
__global__ __launch_bounds__(256, 3) void moe_decode_w2_det_kernel(
    const float* __restrict__ h_f32,
    const uint8_t* __restrict__ w2_u8,
    const void* __restrict__ w2_scale,
    const void* __restrict__ topk_ids,
    const void* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int E, int M, int top_k, int K, int N_inter,
    int scale_k_blocks, int scale_n_stride,
    bool ids_is_i64, int w_dtype_code,
    bool aligned_h, bool aligned_w2,
    int out_dtype_code) {

    __shared__ float smem_warp_sum[8][4];

    const int k_base = static_cast<int>(blockIdx.x) * 4;
    const int m = static_cast<int>(blockIdx.y);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;           // 0..7 (8 warps process slots in parallel!)
    const int sub_in_warp = (tid & 31) >> 3; // 0..3 (4 output columns per CTA)
    const int sub_lane = tid & 7;            // 0..7 (8 lanes * 16B = 128B per step)
    const int k_out = k_base + sub_in_warp;

    float warp_acc = 0.0f;

    for (int slot = warp_id; slot < top_k; slot += 8) {
        const size_t assign_idx = static_cast<size_t>(m) * top_k + slot;
        const int64_t e = read_topk_id(topk_ids, ids_is_i64, assign_idx);
        if (e < 0 || e >= E) {
            continue;
        }
        const float w_slot = read_topk_weight(topk_weights, w_dtype_code, assign_idx);
        const float* h_row = h_f32 + assign_idx * N_inter;
        const uint8_t* w2_e = w2_u8 + static_cast<size_t>(e) * K * N_inter;

        float slot_dot = 0.0f;
        if (k_out < K) {
            const uint8_t* w2_row = w2_e + static_cast<size_t>(k_out) * N_inter;
            if (aligned_h && aligned_w2 && ((N_inter & 127) == 0)) {
                #pragma unroll 2
                for (int nb = 0; nb < N_inter; nb += 128) {
                    const int n_abs = nb + sub_lane * 16;
                    const float4 x0 = __ldg(reinterpret_cast<const float4*>(h_row + n_abs));
                    const float4 x1 = __ldg(reinterpret_cast<const float4*>(h_row + n_abs + 4));
                    const float4 x2 = __ldg(reinterpret_cast<const float4*>(h_row + n_abs + 8));
                    const float4 x3 = __ldg(reinterpret_cast<const float4*>(h_row + n_abs + 12));
                    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w2_row + n_abs));

                    float sw;
                    if constexpr (IS_MXFP8) {
                        const uint8_t* s_e = static_cast<const uint8_t*>(w2_scale) +
                                             static_cast<size_t>(e) * K * scale_n_stride;
                        sw = decode_ue8m0(__ldg(s_e + static_cast<size_t>(k_out) * scale_n_stride + (n_abs >> 5)));
                    } else {
                        const float* s_e = static_cast<const float*>(w2_scale) +
                                           static_cast<size_t>(e) * scale_k_blocks * scale_n_stride;
                        sw = __ldg(s_e + static_cast<size_t>(k_out >> 7) * scale_n_stride + (n_abs >> 7));
                    }
                    slot_dot = fmaf(dot_fp8x16_with_f32(wv, false, x0, x1, x2, x3), sw, slot_dot);
                }
            } else {
                for (int n_abs = sub_lane * 16; n_abs < N_inter; n_abs += 128) {
                    float hv[16];
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        hv[i] = (n_abs + i < N_inter) ? __ldg(h_row + n_abs + i) : 0.0f;
                    }
                    const float4 x0 = make_float4(hv[0], hv[1], hv[2], hv[3]);
                    const float4 x1 = make_float4(hv[4], hv[5], hv[6], hv[7]);
                    const float4 x2 = make_float4(hv[8], hv[9], hv[10], hv[11]);
                    const float4 x3 = make_float4(hv[12], hv[13], hv[14], hv[15]);
                    const uint4 wv = load_fp8_row_vec16(w2_row, n_abs, N_inter, aligned_w2);

                    float sw;
                    if constexpr (IS_MXFP8) {
                        const uint8_t* s_e = static_cast<const uint8_t*>(w2_scale) +
                                             static_cast<size_t>(e) * K * scale_n_stride;
                        sw = decode_ue8m0(__ldg(s_e + static_cast<size_t>(k_out) * scale_n_stride + (n_abs >> 5)));
                    } else {
                        const float* s_e = static_cast<const float*>(w2_scale) +
                                           static_cast<size_t>(e) * scale_k_blocks * scale_n_stride;
                        sw = __ldg(s_e + static_cast<size_t>(k_out >> 7) * scale_n_stride + (n_abs >> 7));
                    }
                    slot_dot = fmaf(dot_fp8x16_with_f32(wv, false, x0, x1, x2, x3), sw, slot_dot);
                }
            }
        }

        #pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) {
            slot_dot += __shfl_xor_sync(0xffffffffu, slot_dot, mask);
        }
        warp_acc = fmaf(slot_dot, w_slot, warp_acc);
    }

    if (sub_lane == 0) {
        smem_warp_sum[warp_id][sub_in_warp] = warp_acc;
    }
    __syncthreads();

    if (warp_id == 0 && sub_lane == 0 && k_out < K) {
        float total_acc = ((smem_warp_sum[0][sub_in_warp] + smem_warp_sum[1][sub_in_warp]) +
                           (smem_warp_sum[2][sub_in_warp] + smem_warp_sum[3][sub_in_warp])) +
                          ((smem_warp_sum[4][sub_in_warp] + smem_warp_sum[5][sub_in_warp]) +
                           (smem_warp_sum[6][sub_in_warp] + smem_warp_sum[7][sub_in_warp]));
        store_scalar_out(out_ptr, out_dtype_code, static_cast<size_t>(m) * K + k_out, total_acc);
    }
}

// Regime 1 Kernel 2 Variant A: Parallel (grid_K, top_k, M) + FP32 atomicAdd (0 barriers!)
template <bool IS_MXFP8>
__global__ __launch_bounds__(128, 4) void moe_decode_w2_atomic_kernel(
    const float* __restrict__ h_f32,
    const uint8_t* __restrict__ w2_u8,
    const void* __restrict__ w2_scale,
    const void* __restrict__ topk_ids,
    const void* __restrict__ topk_weights,
    float* __restrict__ acc_f32,
    int E, int M, int top_k, int K, int N_inter,
    int scale_k_blocks, int scale_n_stride,
    bool ids_is_i64, int w_dtype_code,
    bool aligned_h, bool aligned_w2) {

    const int k_base = static_cast<int>(blockIdx.x) * 16;
    const int slot = static_cast<int>(blockIdx.y);
    const int m = static_cast<int>(blockIdx.z);

    const size_t assign_idx = static_cast<size_t>(m) * top_k + slot;
    const int64_t e = read_topk_id(topk_ids, ids_is_i64, assign_idx);
    if (e < 0 || e >= E) {
        return;
    }
    const float w_slot = read_topk_weight(topk_weights, w_dtype_code, assign_idx);

    const int tid = threadIdx.x;
    const int sub_id = tid >> 3;    // 0..15
    const int sub_lane = tid & 7;   // 0..7
    const int k_out = k_base + sub_id;

    const float* h_row = h_f32 + assign_idx * N_inter;
    const uint8_t* w2_e = w2_u8 + static_cast<size_t>(e) * K * N_inter;

    float slot_dot = 0.0f;

    if (k_out < K) {
        const uint8_t* w2_row = w2_e + static_cast<size_t>(k_out) * N_inter;
        if (aligned_h && aligned_w2 && ((N_inter & 127) == 0)) {
            #pragma unroll 4
            for (int nb = 0; nb < N_inter; nb += 128) {
                const int n_abs = nb + sub_lane * 16;
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(h_row + n_abs));
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(h_row + n_abs + 4));
                const float4 x2 = __ldg(reinterpret_cast<const float4*>(h_row + n_abs + 8));
                const float4 x3 = __ldg(reinterpret_cast<const float4*>(h_row + n_abs + 12));
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w2_row + n_abs));

                float sw;
                if constexpr (IS_MXFP8) {
                    const uint8_t* s_e = static_cast<const uint8_t*>(w2_scale) +
                                         static_cast<size_t>(e) * K * scale_n_stride;
                    sw = decode_ue8m0(__ldg(s_e + static_cast<size_t>(k_out) * scale_n_stride + (n_abs >> 5)));
                } else {
                    const float* s_e = static_cast<const float*>(w2_scale) +
                                       static_cast<size_t>(e) * scale_k_blocks * scale_n_stride;
                    sw = __ldg(s_e + static_cast<size_t>(k_out >> 7) * scale_n_stride + (n_abs >> 7));
                }
                slot_dot = fmaf(dot_fp8x16_with_f32(wv, false, x0, x1, x2, x3), sw, slot_dot);
            }
        } else {
            for (int n_abs = sub_lane * 16; n_abs < N_inter; n_abs += 128) {
                float hv[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    hv[i] = (n_abs + i < N_inter) ? __ldg(h_row + n_abs + i) : 0.0f;
                }
                const float4 x0 = make_float4(hv[0], hv[1], hv[2], hv[3]);
                const float4 x1 = make_float4(hv[4], hv[5], hv[6], hv[7]);
                const float4 x2 = make_float4(hv[8], hv[9], hv[10], hv[11]);
                const float4 x3 = make_float4(hv[12], hv[13], hv[14], hv[15]);
                const uint4 wv = load_fp8_row_vec16(w2_row, n_abs, N_inter, aligned_w2);

                float sw;
                if constexpr (IS_MXFP8) {
                    const uint8_t* s_e = static_cast<const uint8_t*>(w2_scale) +
                                         static_cast<size_t>(e) * K * scale_n_stride;
                    sw = decode_ue8m0(__ldg(s_e + static_cast<size_t>(k_out) * scale_n_stride + (n_abs >> 5)));
                } else {
                    const float* s_e = static_cast<const float*>(w2_scale) +
                                       static_cast<size_t>(e) * scale_k_blocks * scale_n_stride;
                    sw = __ldg(s_e + static_cast<size_t>(k_out >> 7) * scale_n_stride + (n_abs >> 7));
                }
                slot_dot = fmaf(dot_fp8x16_with_f32(wv, false, x0, x1, x2, x3), sw, slot_dot);
            }
        }
    }

    #pragma unroll
    for (int mask = 4; mask >= 1; mask >>= 1) {
        slot_dot += __shfl_xor_sync(0xffffffffu, slot_dot, mask);
    }

    if (sub_lane == 0 && k_out < K) {
        atomicAdd(&acc_f32[static_cast<size_t>(m) * K + k_out], slot_dot * w_slot);
    }
}

// Regime 2 (M > 8): Pure-GPU Zero-Sync Token Bucketing + Grouped HMMA.1688.F32 Kernels

__global__ __launch_bounds__(256) void moe_count_and_place_kernel(
    const void* __restrict__ topk_ids,
    int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ assign_expert,
    int32_t* __restrict__ assign_local_pos,
    int total_assigns,
    int E,
    bool ids_is_i64) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_assigns) {
        return;
    }
    const int64_t e = read_topk_id(topk_ids, ids_is_i64, static_cast<size_t>(idx));
    if (e >= 0 && e < E) {
        const int e32 = static_cast<int>(e);
        const int pos = atomicAdd(&expert_counts[e32], 1);
        assign_expert[idx] = e32;
        assign_local_pos[idx] = pos;
    } else {
        assign_expert[idx] = -1;
        assign_local_pos[idx] = 0;
    }
}

__global__ __launch_bounds__(256) void moe_scan_and_tiles_kernel(
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ d_num_m_tiles,
    int4* __restrict__ tile_info,
    int E,
    int BM) {
    __shared__ int32_t s_row_scan[256];
    __shared__ int32_t s_tile_scan[256];
    __shared__ int32_t s_carry_rows;
    __shared__ int32_t s_carry_tiles;

    const int tid = threadIdx.x;
    if (tid == 0) {
        s_carry_rows = 0;
        s_carry_tiles = 0;
    }
    __syncthreads();

    for (int e_base = 0; e_base < E; e_base += 256) {
        const int e = e_base + tid;
        const int cnt = (e < E) ? expert_counts[e] : 0;
        const int ntiles = (cnt > 0) ? ((cnt + BM - 1) / BM) : 0;
        s_row_scan[tid] = cnt;
        s_tile_scan[tid] = ntiles;
        __syncthreads();

        #pragma unroll
        for (int offset = 1; offset < 256; offset <<= 1) {
            int r_val = s_row_scan[tid];
            int t_val = s_tile_scan[tid];
            if (tid >= offset) {
                r_val += s_row_scan[tid - offset];
                t_val += s_tile_scan[tid - offset];
            }
            __syncthreads();
            s_row_scan[tid] = r_val;
            s_tile_scan[tid] = t_val;
            __syncthreads();
        }

        const int row_excl = s_carry_rows + s_row_scan[tid] - cnt;
        const int tile_excl = s_carry_tiles + s_tile_scan[tid] - ntiles;

        if (e < E) {
            expert_offsets[e] = row_excl;
            for (int t = 0; t < ntiles; ++t) {
                const int start_r = row_excl + t * BM;
                const int valid_r = min(BM, cnt - t * BM);
                tile_info[tile_excl + t] = make_int4(e, start_r, valid_r, 0);
            }
        }
        __syncthreads();
        if (tid == 255) {
            s_carry_rows += s_row_scan[255];
            s_carry_tiles += s_tile_scan[255];
        }
        __syncthreads();
    }

    if (tid == 0) {
        expert_offsets[E] = s_carry_rows;
        *d_num_m_tiles = s_carry_tiles;
    }
}

template <int A_MODE>
__global__ __launch_bounds__(128, 4) void moe_scatter_tokens_kernel(
    const uint16_t* __restrict__ x_u16,
    const void* __restrict__ topk_weights,
    const int32_t* __restrict__ assign_expert,
    const int32_t* __restrict__ assign_local_pos,
    const int32_t* __restrict__ expert_offsets,
    half* __restrict__ x_bucket_fp16,
    float* __restrict__ s_x_bucket,
    int32_t* __restrict__ sorted_token_id,
    float* __restrict__ sorted_weight,
    int total_assigns,
    int top_k,
    int K,
    int num_k_tiles,
    int w_dtype_code,
    bool aligned_x) {

    const int warp_global = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (warp_global >= total_assigns) {
        return;
    }
    const int e = assign_expert[warp_global];
    if (e < 0) {
        return;
    }

    const int lane = threadIdx.x & 31;
    const int grp = lane >> 2;  // 0..7 (8 blocks of 32 elements per warp step = 256 elems)
    const int t4 = lane & 3;    // 0..3 (8 elements per thread)

    const int dest_row = expert_offsets[e] + assign_local_pos[warp_global];
    const int token_m = warp_global / top_k;

    if (lane == 0) {
        sorted_token_id[dest_row] = token_m;
        sorted_weight[dest_row] = read_topk_weight(topk_weights, w_dtype_code, static_cast<size_t>(warp_global));
    }

    const uint16_t* src_row = x_u16 + static_cast<size_t>(token_m) * K;
    half* dst_row = x_bucket_fp16 + static_cast<size_t>(dest_row) * K;
    float* dst_sc = s_x_bucket + static_cast<size_t>(dest_row) * num_k_tiles;
    const bool aligned_dst = ((K & 7) == 0);

    for (int kt_base = 0; kt_base < num_k_tiles; kt_base += 8) {
        const int kt = kt_base + grp;
        const int col = kt * 32 + t4 * 8;
        float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        if (col < K) {
            if (aligned_x && (col + 8 <= K)) {
                uint4 raw = __ldg(reinterpret_cast<const uint4*>(src_row + col));
                const uint16_t* u = reinterpret_cast<const uint16_t*>(&raw);
                if constexpr (A_MODE == A_BF16) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) v[i] = bf16_bits_to_f32(u[i]);
                } else {
                    const half* hp = reinterpret_cast<const half*>(&raw);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) v[i] = __half2float(hp[i]);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (col + i < K) {
                        v[i] = load_act16_elem_f32(src_row, col + i, A_MODE);
                    }
                }
            }
        }

        float m8 = fmaxf(
            fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
            fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        m8 = fmaxf(m8, __shfl_xor_sync(0xffffffffu, m8, 1));
        m8 = fmaxf(m8, __shfl_xor_sync(0xffffffffu, m8, 2));

        const int shift = compute_act_shift_f32(m8);
        const float inv_s = exp2_clamped(-shift);

        if (col < K) {
            __half2 h0 = __floats2half2_rn(v[0] * inv_s, v[1] * inv_s);
            __half2 h1 = __floats2half2_rn(v[2] * inv_s, v[3] * inv_s);
            __half2 h2 = __floats2half2_rn(v[4] * inv_s, v[5] * inv_s);
            __half2 h3 = __floats2half2_rn(v[6] * inv_s, v[7] * inv_s);
            if (aligned_dst && (col + 8 <= K)) {
                uint4 out_u4;
                out_u4.x = *reinterpret_cast<uint32_t*>(&h0);
                out_u4.y = *reinterpret_cast<uint32_t*>(&h1);
                out_u4.z = *reinterpret_cast<uint32_t*>(&h2);
                out_u4.w = *reinterpret_cast<uint32_t*>(&h3);
                *reinterpret_cast<uint4*>(dst_row + col) = out_u4;
            } else {
                half tmp_h[8];
                *reinterpret_cast<__half2*>(&tmp_h[0]) = h0;
                *reinterpret_cast<__half2*>(&tmp_h[2]) = h1;
                *reinterpret_cast<__half2*>(&tmp_h[4]) = h2;
                *reinterpret_cast<__half2*>(&tmp_h[6]) = h3;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (col + i < K) dst_row[col + i] = tmp_h[i];
                }
            }
        }
        if (t4 == 0 && kt < num_k_tiles) {
            dst_sc[kt] = exp2_clamped(shift);
        }
    }
}

template <int BM, int THREADS, int MIN_BLOCKS, bool IS_MXFP8, bool INTERLEAVED>
__global__ __launch_bounds__(THREADS, MIN_BLOCKS) void moe_grouped_w13_act_kernel(
    const half* __restrict__ x_bucket_fp16,
    const float* __restrict__ s_x_bucket,
    const uint8_t* __restrict__ w13_u8,
    const void* __restrict__ w13_scale,
    const int32_t* __restrict__ d_num_m_tiles,
    const int4* __restrict__ tile_info,
    half* __restrict__ h_fp16,
    float* __restrict__ s_h,
    int N_inter, int K,
    int num_k_tiles, int num_h_tiles,
    int scale_n_blocks, int scale_k_stride,
    int max_m_tiles, int grid_n,
    bool use_softcap, float gate_softcap, float up_softcap,
    bool aligned_x, bool aligned_w13) {

    constexpr int BN_INTER = 64;
    constexpr int BN_RAW = 128;
    constexpr int WARPS_N = 4;
    constexpr int WN_INTER = 16;
    constexpr int NUM_WARPS = THREADS / 32;
    constexpr int WARPS_M = NUM_WARPS / WARPS_N;
    constexpr int WM = BM / WARPS_M;
    constexpr int M_TILES = WM / 16;
    static_assert(BM <= THREADS && BN_RAW <= THREADS, "BM and BN_RAW must fit 1-per-thread scale prefetch");

    const int pid = static_cast<int>(blockIdx.x);
    constexpr int GROUP_M = 4;
    const int num_pid_in_group = GROUP_M * grid_n;
    const int group_id_cta = pid / num_pid_in_group;
    const int first_pid_m = group_id_cta * GROUP_M;
    const int group_size_m = min(max_m_tiles - first_pid_m, GROUP_M);
    const int m_tile_idx = first_pid_m + (pid % group_size_m);
    const int n_tile_idx = (pid % num_pid_in_group) / group_size_m;

    if (m_tile_idx >= __ldg(d_num_m_tiles)) {
        return;
    }

    const int4 info = __ldg(tile_info + m_tile_idx);
    const int e = info.x;
    const int row_start = info.y;
    const int tile_m = info.z;
    const int cta_n = n_tile_idx * BN_INTER;
    const int n_w13 = 2 * N_inter;

    extern __shared__ char smem_raw[];
    half* smem_A = reinterpret_cast<half*>(smem_raw);
    half* smem_B = smem_A + 2 * BM * BK;
    float* smem_sB = reinterpret_cast<float*>(smem_B + 2 * BN_RAW * BK);
    float* smem_sA = smem_sB + 2 * BN_RAW;
    uint8_t* smem_u8_sB = reinterpret_cast<uint8_t*>(smem_sA + 2 * BM);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m_idx = warp_id / WARPS_N;
    const int warp_n_idx = warp_id % WARPS_N;
    const int warp_m = warp_m_idx * WM;
    const int warp_n_inter = warp_n_idx * WN_INTER;

    constexpr int A16_ROWS_PER_PASS = THREADS / 4;
    constexpr int A_PASSES = (BM + A16_ROWS_PER_PASS - 1) / A16_ROWS_PER_PASS;
    constexpr int B_ROWS_PER_PASS = THREADS / 2;
    constexpr int B_PASSES = (BN_RAW + B_ROWS_PER_PASS - 1) / B_ROWS_PER_PASS;

    const uint16_t* A_base = reinterpret_cast<const uint16_t*>(x_bucket_fp16) + static_cast<size_t>(row_start) * K;
    const uint8_t* W_e = w13_u8 + static_cast<size_t>(e) * n_w13 * K;

    float acc_g[M_TILES][2][4];
    float acc_u[M_TILES][2][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                acc_g[mi][ni][q] = 0.0f;
                acc_u[mi][ni][q] = 0.0f;
            }
        }
    }

    Bf16Vec8 ldg_a[A_PASSES];
    uint4 ldg_b[B_PASSES];
    float ldg_sa = 0.0f;
    float ldg_sb = 0.0f;

    auto map_w13_row = [&](int local_r, int& global_r, bool& valid_r) {
        const int sub_n = cta_n + (local_r & 63);
        valid_r = (sub_n < N_inter);
        if constexpr (INTERLEAVED) {
            global_r = (local_r < 64) ? (2 * sub_n) : (2 * sub_n + 1);
        } else {
            global_r = (local_r < 64) ? sub_n : (N_inter + sub_n);
        }
    };

    constexpr int SB_RPP = THREADS / 4;
    constexpr int SB_PASSES = (BN_RAW + SB_RPP - 1) / SB_RPP;
    auto refresh_u8_sB = [&](int kt_group_base) {
        if constexpr (IS_MXFP8) {
            const uint8_t* s_e = static_cast<const uint8_t*>(w13_scale) +
                                 static_cast<size_t>(e) * n_w13 * scale_k_stride;
            const int t4 = tid & 3;
            #pragma unroll
            for (int p = 0; p < SB_PASSES; ++p) {
                int r = p * SB_RPP + (tid >> 2);
                if (BN_RAW >= SB_RPP || r < BN_RAW) {
                    int gr = 0;
                    bool vr = false;
                    map_w13_row(r, gr, vr);
                    uint32_t s4 = vr
                        ? load_u8_scale4(s_e + static_cast<size_t>(gr) * scale_k_stride, kt_group_base + t4 * 4, scale_k_stride)
                        : 0x7F7F7F7Fu;
                    *reinterpret_cast<uint32_t*>(smem_u8_sB + r * 16 + t4 * 4) = s4;
                }
            }
        }
    };

    auto issue_loads = [&](int kt) {
        const int k_base = kt * BK;
        const int col_a = (tid & 3) * 8;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * A16_ROWS_PER_PASS + (tid >> 2);
            if (BM >= A16_ROWS_PER_PASS || row_a < BM) {
                ldg_a[p] = load_u16_vec8(A_base, row_a, k_base + col_a, tile_m, K, aligned_x);
            }
        }
        const int col_b = (tid & 1) * 16;
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            int row_b = p * B_ROWS_PER_PASS + (tid >> 1);
            if (BN_RAW >= B_ROWS_PER_PASS || row_b < BN_RAW) {
                int gr = 0;
                bool vr = false;
                map_w13_row(row_b, gr, vr);
                if (vr) {
                    ldg_b[p] = load_fp8_row_vec16(W_e + static_cast<size_t>(gr) * K, k_base + col_b, K, aligned_w13);
                } else {
                    ldg_b[p] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        if (tid < BM) {
            ldg_sa = (tid < tile_m && kt < num_k_tiles)
                ? __ldg(s_x_bucket + static_cast<size_t>(row_start + tid) * num_k_tiles + kt)
                : 0.0f;
        }
        if constexpr (!IS_MXFP8) {
            if (tid < BN_RAW) {
                int gr = 0;
                bool vr = false;
                map_w13_row(tid, gr, vr);
                if (vr) {
                    const float* s_e = static_cast<const float*>(w13_scale) +
                                       static_cast<size_t>(e) * scale_n_blocks * scale_k_stride;
                    ldg_sb = __ldg(s_e + static_cast<size_t>(gr >> 7) * scale_k_stride + (kt >> 2));
                } else {
                    ldg_sb = 0.0f;
                }
            }
        }
    };

    auto commit_stage = [&](int stage, int kt) {
        half* sA_ptr = smem_A + stage * BM * BK;
        half* sB_ptr = smem_B + stage * BN_RAW * BK;
        float* sB_sc_ptr = smem_sB + stage * BN_RAW;
        float* sA_sc_ptr = smem_sA + stage * BM;

        const int col_a = (tid & 3) * 8;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * A16_ROWS_PER_PASS + (tid >> 2);
            if (BM >= A16_ROWS_PER_PASS || row_a < BM) {
                *reinterpret_cast<uint4*>(sA_ptr + swiz32_offset(row_a, col_a)) =
                    *reinterpret_cast<const uint4*>(&ldg_a[p]);
            }
        }
        const int col_b = (tid & 1) * 16;
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            int row_b = p * B_ROWS_PER_PASS + (tid >> 1);
            if (BN_RAW >= B_ROWS_PER_PASS || row_b < BN_RAW) {
                uint4 lo, hi;
                unpack_fp8x16_to_fp16x16(ldg_b[p], false, lo, hi);
                *reinterpret_cast<uint4*>(sB_ptr + swiz32_offset(row_b, col_b)) = lo;
                *reinterpret_cast<uint4*>(sB_ptr + swiz32_offset(row_b, col_b + 8)) = hi;
            }
        }
        if (tid < BM) {
            sA_sc_ptr[tid] = ldg_sa;
        }
        if (tid < BN_RAW) {
            if constexpr (IS_MXFP8) {
                const bool vr = ((cta_n + (tid & 63)) < N_inter);
                sB_sc_ptr[tid] = vr ? decode_ue8m0(smem_u8_sB[tid * 16 + (kt & 15)]) : 0.0f;
            } else {
                sB_sc_ptr[tid] = ldg_sb;
            }
        }
    };

    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int lane16 = lane & 15;

    if (num_k_tiles > 0) {
        if constexpr (IS_MXFP8) {
            refresh_u8_sB(0);
        }
        issue_loads(0);
        if constexpr (IS_MXFP8) {
            __syncthreads();
        }
        commit_stage(0, 0);
        __syncthreads();

        for (int kt = 0; kt < num_k_tiles; ++kt) {
            const int cur_stage = kt & 1;
            if (kt + 1 < num_k_tiles) {
                issue_loads(kt + 1);
            }

            const half* sA_cur = smem_A + cur_stage * BM * BK;
            const half* sB_cur = smem_B + cur_stage * BN_RAW * BK;
            const float* sB_sc_cur = smem_sB + cur_stage * BN_RAW;
            const float* sA_sc_cur = smem_sA + cur_stage * BM;

            float sa_step[M_TILES][2];
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                sa_step[mi][0] = sA_sc_cur[warp_m + mi * 16 + group_id];
                sa_step[mi][1] = sA_sc_cur[warp_m + mi * 16 + group_id + 8];
            }

            // Pass 0: gate (rows 0..63 in smem_B), Pass 1: up (rows 64..127 in smem_B)
            #pragma unroll
            for (int gu = 0; gu < 2; ++gu) {
                float tmp[M_TILES][2][4];
                const int b_row_base = gu * 64 + warp_n_inter;
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint32_t a_frag[M_TILES][2];
                    if constexpr (M_TILES == 1) {
                        ldmatrix_x2(a_frag[0], sA_cur + swiz32_offset(warp_m + lane16, kk * 8));
                    } else {
                        #pragma unroll
                        for (int mg = 0; mg < M_TILES / 2; ++mg) {
                            uint32_t r[4];
                            ldmatrix_x4(r, sA_cur + swiz32_offset(warp_m + mg * 32 + lane, kk * 8));
                            a_frag[mg * 2 + 0][0] = r[0];
                            a_frag[mg * 2 + 0][1] = r[1];
                            a_frag[mg * 2 + 1][0] = r[2];
                            a_frag[mg * 2 + 1][1] = r[3];
                        }
                    }

                    uint32_t b_frag[2];
                    ldmatrix_x2(b_frag, sB_cur + swiz32_offset(b_row_base + lane16, kk * 8));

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
                    const float2 sb_pair = *reinterpret_cast<const float2*>(
                        sB_sc_cur + b_row_base + ni * 8 + tid_in_grp * 2);
                    #pragma unroll
                    for (int mi = 0; mi < M_TILES; ++mi) {
                        if (gu == 0) {
                            acc_g[mi][ni][0] = fmaf(tmp[mi][ni][0] * sa_step[mi][0], sb_pair.x, acc_g[mi][ni][0]);
                            acc_g[mi][ni][1] = fmaf(tmp[mi][ni][1] * sa_step[mi][0], sb_pair.y, acc_g[mi][ni][1]);
                            acc_g[mi][ni][2] = fmaf(tmp[mi][ni][2] * sa_step[mi][1], sb_pair.x, acc_g[mi][ni][2]);
                            acc_g[mi][ni][3] = fmaf(tmp[mi][ni][3] * sa_step[mi][1], sb_pair.y, acc_g[mi][ni][3]);
                        } else {
                            acc_u[mi][ni][0] = fmaf(tmp[mi][ni][0] * sa_step[mi][0], sb_pair.x, acc_u[mi][ni][0]);
                            acc_u[mi][ni][1] = fmaf(tmp[mi][ni][1] * sa_step[mi][0], sb_pair.y, acc_u[mi][ni][1]);
                            acc_u[mi][ni][2] = fmaf(tmp[mi][ni][2] * sa_step[mi][1], sb_pair.x, acc_u[mi][ni][2]);
                            acc_u[mi][ni][3] = fmaf(tmp[mi][ni][3] * sa_step[mi][1], sb_pair.y, acc_u[mi][ni][3]);
                        }
                    }
                }
            }

            if (kt + 1 < num_k_tiles) {
                if constexpr (IS_MXFP8) {
                    if (((kt + 1) & 15) == 0) {
                        refresh_u8_sB(kt + 1);
                        __syncthreads();
                    }
                }
                commit_stage(cur_stage ^ 1, kt + 1);
                __syncthreads();
            }
        }
    }

    // Fused SwiGLU / softcapped SwiGLU + exact 1x32 2^E FP16 pack into (h_fp16, s_h)
    __syncthreads();
    float* smem_hmax = reinterpret_cast<float*>(smem_A);  // NUM_WARPS * 32 floats <= 1024B <= smem_A

    float h_vals[M_TILES][2][4];
    float max_r[M_TILES][2];

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const int r0 = warp_m + mi * 16 + group_id;
        const int r1 = r0 + 8;
        float m0 = 0.0f;
        float m1 = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c0 = cta_n + warp_n_inter + ni * 8 + tid_in_grp * 2;
            const bool vc0 = (c0 < N_inter);
            const bool vc1 = (c0 + 1 < N_inter);

            float y00 = (r0 < tile_m && vc0)
                ? apply_moe_act_f32(acc_g[mi][ni][0], acc_u[mi][ni][0], use_softcap, gate_softcap, up_softcap)
                : 0.0f;
            float y01 = (r0 < tile_m && vc1)
                ? apply_moe_act_f32(acc_g[mi][ni][1], acc_u[mi][ni][1], use_softcap, gate_softcap, up_softcap)
                : 0.0f;
            float y10 = (r1 < tile_m && vc0)
                ? apply_moe_act_f32(acc_g[mi][ni][2], acc_u[mi][ni][2], use_softcap, gate_softcap, up_softcap)
                : 0.0f;
            float y11 = (r1 < tile_m && vc1)
                ? apply_moe_act_f32(acc_g[mi][ni][3], acc_u[mi][ni][3], use_softcap, gate_softcap, up_softcap)
                : 0.0f;

            h_vals[mi][ni][0] = y00;
            h_vals[mi][ni][1] = y01;
            h_vals[mi][ni][2] = y10;
            h_vals[mi][ni][3] = y11;

            m0 = fmaxf(m0, fmaxf(fabsf(y00), fabsf(y01)));
            m1 = fmaxf(m1, fmaxf(fabsf(y10), fabsf(y11)));
        }
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
        max_r[mi][0] = m0;
        max_r[mi][1] = m1;
        if (tid_in_grp == 0) {
            smem_hmax[warp_id * 32 + mi * 16 + group_id] = m0;
            smem_hmax[warp_id * 32 + mi * 16 + group_id + 8] = m1;
        }
    }
    __syncthreads();

    const int partner_warp = warp_id ^ 1;
    const int kt_h = (cta_n + (warp_n_idx & ~1) * WN_INTER) >> 5;

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const int r0 = warp_m + mi * 16 + group_id;
        const int r1 = r0 + 8;
        const float full_m0 = fmaxf(max_r[mi][0], smem_hmax[partner_warp * 32 + mi * 16 + group_id]);
        const float full_m1 = fmaxf(max_r[mi][1], smem_hmax[partner_warp * 32 + mi * 16 + group_id + 8]);
        const int shift0 = compute_act_shift_f32(full_m0);
        const int shift1 = compute_act_shift_f32(full_m1);
        const float inv0 = exp2_clamped(-shift0);
        const float inv1 = exp2_clamped(-shift1);

        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c0 = cta_n + warp_n_inter + ni * 8 + tid_in_grp * 2;
            if (r0 < tile_m) {
                half* dst0 = h_fp16 + static_cast<size_t>(row_start + r0) * N_inter;
                if ((N_inter & 1) == 0 && c0 + 1 < N_inter) {
                    *reinterpret_cast<__half2*>(dst0 + c0) =
                        __floats2half2_rn(h_vals[mi][ni][0] * inv0, h_vals[mi][ni][1] * inv0);
                } else {
                    if (c0 < N_inter) dst0[c0] = __float2half_rn(h_vals[mi][ni][0] * inv0);
                    if (c0 + 1 < N_inter) dst0[c0 + 1] = __float2half_rn(h_vals[mi][ni][1] * inv0);
                }
            }
            if (r1 < tile_m) {
                half* dst1 = h_fp16 + static_cast<size_t>(row_start + r1) * N_inter;
                if ((N_inter & 1) == 0 && c0 + 1 < N_inter) {
                    *reinterpret_cast<__half2*>(dst1 + c0) =
                        __floats2half2_rn(h_vals[mi][ni][2] * inv1, h_vals[mi][ni][3] * inv1);
                } else {
                    if (c0 < N_inter) dst1[c0] = __float2half_rn(h_vals[mi][ni][2] * inv1);
                    if (c0 + 1 < N_inter) dst1[c0 + 1] = __float2half_rn(h_vals[mi][ni][3] * inv1);
                }
            }
        }

        if ((warp_n_idx & 1) == 0 && tid_in_grp == 0 && kt_h < num_h_tiles) {
            if (r0 < tile_m) {
                s_h[static_cast<size_t>(row_start + r0) * num_h_tiles + kt_h] = exp2_clamped(shift0);
            }
            if (r1 < tile_m) {
                s_h[static_cast<size_t>(row_start + r1) * num_h_tiles + kt_h] = exp2_clamped(shift1);
            }
        }
    }
}

template <int BM, int BN, int WM, int WN, int THREADS, int MIN_BLOCKS, bool IS_MXFP8>
__global__ __launch_bounds__(THREADS, MIN_BLOCKS) void moe_grouped_w2_kernel(
    const half* __restrict__ h_fp16,
    const float* __restrict__ s_h,
    const uint8_t* __restrict__ w2_u8,
    const void* __restrict__ w2_scale,
    const int32_t* __restrict__ d_num_m_tiles,
    const int4* __restrict__ tile_info,
    const int32_t* __restrict__ sorted_token_id,
    const float* __restrict__ sorted_weight,
    float* __restrict__ out_f32,
    int K, int N_inter,
    int num_h_tiles,
    int scale_k_blocks, int scale_n_stride,
    int max_m_tiles, int grid_k,
    bool aligned_h, bool aligned_w2) {

    constexpr int WARPS_M = BM / WM;
    constexpr int WARPS_N = BN / WN;
    static_assert(WARPS_M * WARPS_N == THREADS / 32, "Warp decomposition must cover full CTA tile");
    static_assert(BM <= THREADS && BN <= THREADS, "BM and BN must fit 1-per-thread scale prefetch");
    constexpr int M_TILES = WM / 16;
    constexpr int N_SUB16 = WN / 16;

    const int pid = static_cast<int>(blockIdx.x);
    constexpr int GROUP_M = 4;
    const int num_pid_in_group = GROUP_M * grid_k;
    const int group_id_cta = pid / num_pid_in_group;
    const int first_pid_m = group_id_cta * GROUP_M;
    const int group_size_m = min(max_m_tiles - first_pid_m, GROUP_M);
    const int m_tile_idx = first_pid_m + (pid % group_size_m);
    const int k_tile_idx = (pid % num_pid_in_group) / group_size_m;

    if (m_tile_idx >= __ldg(d_num_m_tiles)) {
        return;
    }

    const int4 info = __ldg(tile_info + m_tile_idx);
    const int e = info.x;
    const int row_start = info.y;
    const int tile_m = info.z;
    const int cta_k = k_tile_idx * BN;

    extern __shared__ char smem_raw[];
    half* smem_A = reinterpret_cast<half*>(smem_raw);
    half* smem_B = smem_A + 2 * BM * BK;
    float* smem_sB = reinterpret_cast<float*>(smem_B + 2 * BN * BK);
    float* smem_sA = smem_sB + 2 * BN;
    uint8_t* smem_u8_sB = reinterpret_cast<uint8_t*>(smem_sA + 2 * BM);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id / WARPS_N) * WM;
    const int warp_n = (warp_id % WARPS_N) * WN;

    constexpr int A16_ROWS_PER_PASS = THREADS / 4;
    constexpr int A_PASSES = (BM + A16_ROWS_PER_PASS - 1) / A16_ROWS_PER_PASS;
    constexpr int B_ROWS_PER_PASS = THREADS / 2;
    constexpr int B_PASSES = (BN + B_ROWS_PER_PASS - 1) / B_ROWS_PER_PASS;

    const uint16_t* A_base = reinterpret_cast<const uint16_t*>(h_fp16) + static_cast<size_t>(row_start) * N_inter;
    const uint8_t* W2_e = w2_u8 + static_cast<size_t>(e) * K * N_inter;

    float acc[M_TILES][N_SUB16 * 2][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N_SUB16 * 2; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    Bf16Vec8 ldg_a[A_PASSES];
    uint4 ldg_b[B_PASSES];
    float ldg_sa = 0.0f;
    float ldg_sb = 0.0f;

    constexpr int SB_RPP = THREADS / 4;
    constexpr int SB_PASSES = (BN + SB_RPP - 1) / SB_RPP;
    auto refresh_u8_sB = [&](int kt_group_base) {
        if constexpr (IS_MXFP8) {
            const uint8_t* s_e = static_cast<const uint8_t*>(w2_scale) +
                                 static_cast<size_t>(e) * K * scale_n_stride;
            const int t4 = tid & 3;
            #pragma unroll
            for (int p = 0; p < SB_PASSES; ++p) {
                int r = p * SB_RPP + (tid >> 2);
                if (BN >= SB_RPP || r < BN) {
                    uint32_t s4 = ((cta_k + r) < K)
                        ? load_u8_scale4(
                              s_e + static_cast<size_t>(cta_k + r) * scale_n_stride,
                              kt_group_base + t4 * 4,
                              scale_n_stride)
                        : 0x7F7F7F7Fu;
                    *reinterpret_cast<uint32_t*>(smem_u8_sB + r * 16 + t4 * 4) = s4;
                }
            }
        }
    };

    auto issue_loads = [&](int kt) {
        const int n_base = kt * BK;
        const int col_a = (tid & 3) * 8;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * A16_ROWS_PER_PASS + (tid >> 2);
            if (BM >= A16_ROWS_PER_PASS || row_a < BM) {
                ldg_a[p] = load_u16_vec8(A_base, row_a, n_base + col_a, tile_m, N_inter, aligned_h);
            }
        }
        const int col_b = (tid & 1) * 16;
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            int row_b = p * B_ROWS_PER_PASS + (tid >> 1);
            if (BN >= B_ROWS_PER_PASS || row_b < BN) {
                ldg_b[p] = load_fp8_vec16(W2_e, cta_k + row_b, n_base + col_b, K, N_inter, aligned_w2);
            }
        }
        if (tid < BM) {
            ldg_sa = (tid < tile_m && kt < num_h_tiles)
                ? __ldg(s_h + static_cast<size_t>(row_start + tid) * num_h_tiles + kt)
                : 0.0f;
        }
        if constexpr (!IS_MXFP8) {
            if (tid < BN) {
                if ((cta_k + tid) < K) {
                    const float* s_e = static_cast<const float*>(w2_scale) +
                                       static_cast<size_t>(e) * scale_k_blocks * scale_n_stride;
                    ldg_sb = __ldg(s_e + static_cast<size_t>((cta_k + tid) >> 7) * scale_n_stride + (kt >> 2));
                } else {
                    ldg_sb = 0.0f;
                }
            }
        }
    };

    auto commit_stage = [&](int stage, int kt) {
        half* sA_ptr = smem_A + stage * BM * BK;
        half* sB_ptr = smem_B + stage * BN * BK;
        float* sB_sc_ptr = smem_sB + stage * BN;
        float* sA_sc_ptr = smem_sA + stage * BM;

        const int col_a = (tid & 3) * 8;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * A16_ROWS_PER_PASS + (tid >> 2);
            if (BM >= A16_ROWS_PER_PASS || row_a < BM) {
                *reinterpret_cast<uint4*>(sA_ptr + swiz32_offset(row_a, col_a)) =
                    *reinterpret_cast<const uint4*>(&ldg_a[p]);
            }
        }
        const int col_b = (tid & 1) * 16;
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            int row_b = p * B_ROWS_PER_PASS + (tid >> 1);
            if (BN >= B_ROWS_PER_PASS || row_b < BN) {
                uint4 lo, hi;
                unpack_fp8x16_to_fp16x16(ldg_b[p], false, lo, hi);
                *reinterpret_cast<uint4*>(sB_ptr + swiz32_offset(row_b, col_b)) = lo;
                *reinterpret_cast<uint4*>(sB_ptr + swiz32_offset(row_b, col_b + 8)) = hi;
            }
        }
        if (tid < BM) {
            sA_sc_ptr[tid] = ldg_sa;
        }
        if (tid < BN) {
            if constexpr (IS_MXFP8) {
                sB_sc_ptr[tid] = ((cta_k + tid) < K) ? decode_ue8m0(smem_u8_sB[tid * 16 + (kt & 15)]) : 0.0f;
            } else {
                sB_sc_ptr[tid] = ldg_sb;
            }
        }
    };

    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int lane16 = lane & 15;

    if (num_h_tiles > 0) {
        if constexpr (IS_MXFP8) {
            refresh_u8_sB(0);
        }
        issue_loads(0);
        if constexpr (IS_MXFP8) {
            __syncthreads();
        }
        commit_stage(0, 0);
        __syncthreads();

        for (int kt = 0; kt < num_h_tiles; ++kt) {
            const int cur_stage = kt & 1;
            if (kt + 1 < num_h_tiles) {
                issue_loads(kt + 1);
            }

            const half* sA_cur = smem_A + cur_stage * BM * BK;
            const half* sB_cur = smem_B + cur_stage * BN * BK;
            const float* sB_sc_cur = smem_sB + cur_stage * BN;
            const float* sA_sc_cur = smem_sA + cur_stage * BM;

            float sa_step[M_TILES][2];
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                sa_step[mi][0] = sA_sc_cur[warp_m + mi * 16 + group_id];
                sa_step[mi][1] = sA_sc_cur[warp_m + mi * 16 + group_id + 8];
            }

            #pragma unroll
            for (int nsg = 0; nsg < N_SUB16; ++nsg) {
                float tmp[M_TILES][2][4];
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint32_t a_frag[M_TILES][2];
                    if constexpr (M_TILES == 1) {
                        ldmatrix_x2(a_frag[0], sA_cur + swiz32_offset(warp_m + lane16, kk * 8));
                    } else {
                        #pragma unroll
                        for (int mg = 0; mg < M_TILES / 2; ++mg) {
                            uint32_t r[4];
                            ldmatrix_x4(r, sA_cur + swiz32_offset(warp_m + mg * 32 + lane, kk * 8));
                            a_frag[mg * 2 + 0][0] = r[0];
                            a_frag[mg * 2 + 0][1] = r[1];
                            a_frag[mg * 2 + 1][0] = r[2];
                            a_frag[mg * 2 + 1][1] = r[3];
                        }
                    }

                    uint32_t b_frag[2];
                    ldmatrix_x2(b_frag, sB_cur + swiz32_offset(warp_n + nsg * 16 + lane16, kk * 8));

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
                    const float2 sb_pair = *reinterpret_cast<const float2*>(
                        sB_sc_cur + warp_n + nsg * 16 + ni * 8 + tid_in_grp * 2);
                    #pragma unroll
                    for (int mi = 0; mi < M_TILES; ++mi) {
                        acc[mi][nsg * 2 + ni][0] = fmaf(tmp[mi][ni][0] * sa_step[mi][0], sb_pair.x, acc[mi][nsg * 2 + ni][0]);
                        acc[mi][nsg * 2 + ni][1] = fmaf(tmp[mi][ni][1] * sa_step[mi][0], sb_pair.y, acc[mi][nsg * 2 + ni][1]);
                        acc[mi][nsg * 2 + ni][2] = fmaf(tmp[mi][ni][2] * sa_step[mi][1], sb_pair.x, acc[mi][nsg * 2 + ni][2]);
                        acc[mi][nsg * 2 + ni][3] = fmaf(tmp[mi][ni][3] * sa_step[mi][1], sb_pair.y, acc[mi][nsg * 2 + ni][3]);
                    }
                }
            }

            if (kt + 1 < num_h_tiles) {
                if constexpr (IS_MXFP8) {
                    if (((kt + 1) & 15) == 0) {
                        refresh_u8_sB(kt + 1);
                        __syncthreads();
                    }
                }
                commit_stage(cur_stage ^ 1, kt + 1);
                __syncthreads();
            }
        }
    }

    // Weighted FP32 scatter-add back to token outputs out_f32 [M, K]
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const int r0 = warp_m + mi * 16 + group_id;
        const int r1 = r0 + 8;
        const int tok0 = (r0 < tile_m) ? __ldg(sorted_token_id + row_start + r0) : -1;
        const int tok1 = (r1 < tile_m) ? __ldg(sorted_token_id + row_start + r1) : -1;
        const float w0 = (r0 < tile_m) ? __ldg(sorted_weight + row_start + r0) : 0.0f;
        const float w1 = (r1 < tile_m) ? __ldg(sorted_weight + row_start + r1) : 0.0f;

        #pragma unroll
        for (int ni = 0; ni < N_SUB16 * 2; ++ni) {
            const int out_c0 = cta_k + warp_n + ni * 8 + tid_in_grp * 2;
            if (tok0 >= 0) {
                float* dst0 = out_f32 + static_cast<size_t>(tok0) * K;
                if (out_c0 < K) atomicAdd(dst0 + out_c0, acc[mi][ni][0] * w0);
                if (out_c0 + 1 < K) atomicAdd(dst0 + out_c0 + 1, acc[mi][ni][1] * w0);
            }
            if (tok1 >= 0) {
                float* dst1 = out_f32 + static_cast<size_t>(tok1) * K;
                if (out_c0 < K) atomicAdd(dst1 + out_c0, acc[mi][ni][2] * w1);
                if (out_c0 + 1 < K) atomicAdd(dst1 + out_c0 + 1, acc[mi][ni][3] * w1);
            }
        }
    }
}

template <bool IS_MXFP8, int A_MODE>
void run_moe_decode_regime(
    const uint16_t* x_u16,
    const uint8_t* w13_u8,
    const void* w13_scale,
    const uint8_t* w2_u8,
    const void* w2_scale,
    const void* topk_ids,
    const void* topk_weights,
    void* out_ptr,
    int E, int M, int top_k, int N_inter, int K,
    int w13_scale_n_blocks, int w13_scale_k_stride,
    int w2_scale_k_blocks, int w2_scale_n_stride,
    bool ids_is_i64, int w_dtype_code,
    bool interleaved, bool use_softcap, float gate_softcap, float up_softcap,
    bool use_atomic_w2,
    int out_dtype_code,
    const torch::TensorOptions& f32_opts,
    cudaStream_t stream) {

    auto h_buf = torch::empty(
        {static_cast<int64_t>(M), static_cast<int64_t>(top_k), static_cast<int64_t>(N_inter)}, f32_opts);
    float* h_ptr = h_buf.data_ptr<float>();

    const bool aligned_x = ((reinterpret_cast<uintptr_t>(x_u16) % 16u) == 0u) && ((K % 8) == 0);
    const bool aligned_w13 = ((reinterpret_cast<uintptr_t>(w13_u8) % 16u) == 0u) && ((K % 16) == 0);
    const bool aligned_h = ((reinterpret_cast<uintptr_t>(h_ptr) % 16u) == 0u) && ((N_inter % 16) == 0);
    const bool aligned_w2 = ((reinterpret_cast<uintptr_t>(w2_u8) % 16u) == 0u) && ((N_inter % 16) == 0);

    dim3 grid_w13(
        static_cast<unsigned int>((N_inter + 7) / 8),
        static_cast<unsigned int>(top_k),
        static_cast<unsigned int>(M));

    if (interleaved) {
        moe_decode_w13_kernel<IS_MXFP8, A_MODE, true><<<grid_w13, 64, 0, stream>>>(
            x_u16, w13_u8, w13_scale, topk_ids, h_ptr,
            E, M, top_k, N_inter, K, w13_scale_n_blocks, w13_scale_k_stride,
            ids_is_i64, use_softcap, gate_softcap, up_softcap, aligned_x, aligned_w13);
    } else {
        moe_decode_w13_kernel<IS_MXFP8, A_MODE, false><<<grid_w13, 64, 0, stream>>>(
            x_u16, w13_u8, w13_scale, topk_ids, h_ptr,
            E, M, top_k, N_inter, K, w13_scale_n_blocks, w13_scale_k_stride,
            ids_is_i64, use_softcap, gate_softcap, up_softcap, aligned_x, aligned_w13);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (!use_atomic_w2) {
        dim3 grid_w2(static_cast<unsigned int>((K + 3) / 4), static_cast<unsigned int>(M));
        moe_decode_w2_det_kernel<IS_MXFP8><<<grid_w2, 256, 0, stream>>>(
            h_ptr, w2_u8, w2_scale, topk_ids, topk_weights, out_ptr,
            E, M, top_k, K, N_inter, w2_scale_k_blocks, w2_scale_n_stride,
            ids_is_i64, w_dtype_code, aligned_h, aligned_w2, out_dtype_code);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        torch::Tensor acc_buf;
        float* acc_ptr = nullptr;
        if (out_dtype_code == OUT_FP32_CODE) {
            acc_ptr = static_cast<float*>(out_ptr);
        } else {
            acc_buf = torch::empty({static_cast<int64_t>(M), static_cast<int64_t>(K)}, f32_opts);
            acc_ptr = acc_buf.data_ptr<float>();
        }
        AT_CUDA_CHECK(cudaMemsetAsync(acc_ptr, 0, static_cast<size_t>(M) * K * sizeof(float), stream));
        dim3 grid_w2(
            static_cast<unsigned int>((K + 15) / 16),
            static_cast<unsigned int>(top_k),
            static_cast<unsigned int>(M));
        moe_decode_w2_atomic_kernel<IS_MXFP8><<<grid_w2, 128, 0, stream>>>(
            h_ptr, w2_u8, w2_scale, topk_ids, topk_weights, acc_ptr,
            E, M, top_k, K, N_inter, w2_scale_k_blocks, w2_scale_n_stride,
            ids_is_i64, w_dtype_code, aligned_h, aligned_w2);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        if (out_dtype_code != OUT_FP32_CODE) {
            const size_t total = static_cast<size_t>(M) * K;
            const unsigned int blocks = static_cast<unsigned int>(((total + 1) / 2 + 255) / 256);
            cast_f32_to_out_kernel<<<blocks, 256, 0, stream>>>(acc_ptr, out_ptr, total, out_dtype_code);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }
}

template <bool IS_MXFP8, int A_MODE>
void run_moe_prefill_regime(
    const uint16_t* x_u16,
    const uint8_t* w13_u8,
    const void* w13_scale,
    const uint8_t* w2_u8,
    const void* w2_scale,
    const void* topk_ids,
    const void* topk_weights,
    void* out_ptr,
    int E, int M, int top_k, int N_inter, int K,
    int w13_scale_n_blocks, int w13_scale_k_stride,
    int w2_scale_k_blocks, int w2_scale_n_stride,
    bool ids_is_i64, int w_dtype_code,
    bool interleaved, bool use_softcap, float gate_softcap, float up_softcap,
    int out_dtype_code,
    const torch::TensorOptions& dev_opts,
    cudaStream_t stream) {

    const int64_t total_assigns64 = static_cast<int64_t>(M) * top_k;
    TORCH_CHECK(total_assigns64 <= 2147483647LL, "M * top_k exceeds int32 range in grouped MoE");
    const int total_assigns = static_cast<int>(total_assigns64);

    const bool use_bm64 = (total_assigns64 > static_cast<int64_t>(E) * 20LL);
    const int BM = use_bm64 ? 64 : 16;
    const int max_m_tiles = std::max(1, std::min(total_assigns, (total_assigns / BM) + E));

    auto i32_opts = dev_opts.dtype(at::kInt);
    auto f32_opts = dev_opts.dtype(at::kFloat);
    auto f16_opts = dev_opts.dtype(at::kHalf);

    // Pack all integer metadata into one allocation to minimize allocator overhead
    const int64_t meta_i32_len =
        static_cast<int64_t>(E) +
        static_cast<int64_t>(total_assigns) * 2 +
        static_cast<int64_t>(E + 1) +
        1 +
        static_cast<int64_t>(total_assigns) +
        3 +  // alignment padding for int4 tile_info
        static_cast<int64_t>(max_m_tiles) * 4;
    auto meta_buf = torch::empty({meta_i32_len}, i32_opts);
    int32_t* meta_ptr = meta_buf.data_ptr<int32_t>();
    int32_t* expert_counts = meta_ptr;
    int32_t* assign_expert = expert_counts + E;
    int32_t* assign_local_pos = assign_expert + total_assigns;
    int32_t* expert_offsets = assign_local_pos + total_assigns;
    int32_t* d_num_m_tiles = expert_offsets + (E + 1);
    int32_t* sorted_token_id = d_num_m_tiles + 1;
    uintptr_t ti_raw = (reinterpret_cast<uintptr_t>(sorted_token_id + total_assigns) + 15u) & ~uintptr_t(15u);
    int4* tile_info = reinterpret_cast<int4*>(ti_raw);

    AT_CUDA_CHECK(cudaMemsetAsync(expert_counts, 0, static_cast<size_t>(E) * sizeof(int32_t), stream));

    const unsigned int count_blocks = static_cast<unsigned int>((total_assigns + 255) / 256);
    moe_count_and_place_kernel<<<count_blocks, 256, 0, stream>>>(
        topk_ids, expert_counts, assign_expert, assign_local_pos, total_assigns, E, ids_is_i64);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    moe_scan_and_tiles_kernel<<<1, 256, 0, stream>>>(
        expert_counts, expert_offsets, d_num_m_tiles, tile_info, E, BM);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int num_k_tiles = (K + 31) / 32;
    const int num_h_tiles = (N_inter + 31) / 32;

    auto x_bucket_fp16 = torch::empty({total_assigns64, static_cast<int64_t>(K)}, f16_opts);
    auto s_x_bucket = torch::empty({total_assigns64, static_cast<int64_t>(num_k_tiles)}, f32_opts);
    auto sorted_weight = torch::empty({total_assigns64}, f32_opts);

    const bool aligned_x = ((reinterpret_cast<uintptr_t>(x_u16) % 16u) == 0u) && ((K % 8) == 0);
    const unsigned int scatter_blocks = static_cast<unsigned int>((total_assigns + 3) / 4);
    moe_scatter_tokens_kernel<A_MODE><<<scatter_blocks, 128, 0, stream>>>(
        x_u16,
        topk_weights,
        assign_expert,
        assign_local_pos,
        expert_offsets,
        reinterpret_cast<half*>(x_bucket_fp16.data_ptr<at::Half>()),
        s_x_bucket.data_ptr<float>(),
        sorted_token_id,
        sorted_weight.data_ptr<float>(),
        total_assigns,
        top_k,
        K,
        num_k_tiles,
        w_dtype_code,
        aligned_x);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto h_fp16 = torch::empty({total_assigns64, static_cast<int64_t>(N_inter)}, f16_opts);
    auto s_h = torch::empty({total_assigns64, static_cast<int64_t>(num_h_tiles)}, f32_opts);

    const bool aligned_xb = ((K % 8) == 0);
    const bool aligned_w13 = ((reinterpret_cast<uintptr_t>(w13_u8) % 16u) == 0u) && ((K % 16) == 0);
    const bool aligned_h = ((N_inter % 8) == 0);
    const bool aligned_w2 = ((reinterpret_cast<uintptr_t>(w2_u8) % 16u) == 0u) && ((N_inter % 16) == 0);

    const int grid_n_w13 = (N_inter + 63) / 64;
    const int64_t ctas_w13_64 = static_cast<int64_t>(max_m_tiles) * grid_n_w13;
    TORCH_CHECK(ctas_w13_64 <= 2147483647LL, "moe_grouped_w13 CTA grid exceeds CUDA maxGridSize.x");

    if (!use_bm64) {
        constexpr size_t smem_w13_s =
            sizeof(half) * (2 * 16 * BK + 2 * 128 * BK) + sizeof(float) * (2 * 128 + 2 * 16) +
            (IS_MXFP8 ? static_cast<size_t>(128 * 16) : 0);
        if (interleaved) {
            moe_grouped_w13_act_kernel<16, 128, 2, IS_MXFP8, true>
                <<<static_cast<unsigned int>(ctas_w13_64), 128, smem_w13_s, stream>>>(
                    reinterpret_cast<const half*>(x_bucket_fp16.data_ptr<at::Half>()),
                    s_x_bucket.data_ptr<float>(),
                    w13_u8, w13_scale, d_num_m_tiles, tile_info,
                    reinterpret_cast<half*>(h_fp16.data_ptr<at::Half>()),
                    s_h.data_ptr<float>(),
                    N_inter, K, num_k_tiles, num_h_tiles,
                    w13_scale_n_blocks, w13_scale_k_stride,
                    max_m_tiles, grid_n_w13,
                    use_softcap, gate_softcap, up_softcap,
                    aligned_xb, aligned_w13);
        } else {
            moe_grouped_w13_act_kernel<16, 128, 2, IS_MXFP8, false>
                <<<static_cast<unsigned int>(ctas_w13_64), 128, smem_w13_s, stream>>>(
                    reinterpret_cast<const half*>(x_bucket_fp16.data_ptr<at::Half>()),
                    s_x_bucket.data_ptr<float>(),
                    w13_u8, w13_scale, d_num_m_tiles, tile_info,
                    reinterpret_cast<half*>(h_fp16.data_ptr<at::Half>()),
                    s_h.data_ptr<float>(),
                    N_inter, K, num_k_tiles, num_h_tiles,
                    w13_scale_n_blocks, w13_scale_k_stride,
                    max_m_tiles, grid_n_w13,
                    use_softcap, gate_softcap, up_softcap,
                    aligned_xb, aligned_w13);
        }
    } else {
        constexpr size_t smem_w13_l =
            sizeof(half) * (2 * 64 * BK + 2 * 128 * BK) + sizeof(float) * (2 * 128 + 2 * 64) +
            (IS_MXFP8 ? static_cast<size_t>(128 * 16) : 0);
        if (interleaved) {
            moe_grouped_w13_act_kernel<64, 256, 2, IS_MXFP8, true>
                <<<static_cast<unsigned int>(ctas_w13_64), 256, smem_w13_l, stream>>>(
                    reinterpret_cast<const half*>(x_bucket_fp16.data_ptr<at::Half>()),
                    s_x_bucket.data_ptr<float>(),
                    w13_u8, w13_scale, d_num_m_tiles, tile_info,
                    reinterpret_cast<half*>(h_fp16.data_ptr<at::Half>()),
                    s_h.data_ptr<float>(),
                    N_inter, K, num_k_tiles, num_h_tiles,
                    w13_scale_n_blocks, w13_scale_k_stride,
                    max_m_tiles, grid_n_w13,
                    use_softcap, gate_softcap, up_softcap,
                    aligned_xb, aligned_w13);
        } else {
            moe_grouped_w13_act_kernel<64, 256, 2, IS_MXFP8, false>
                <<<static_cast<unsigned int>(ctas_w13_64), 256, smem_w13_l, stream>>>(
                    reinterpret_cast<const half*>(x_bucket_fp16.data_ptr<at::Half>()),
                    s_x_bucket.data_ptr<float>(),
                    w13_u8, w13_scale, d_num_m_tiles, tile_info,
                    reinterpret_cast<half*>(h_fp16.data_ptr<at::Half>()),
                    s_h.data_ptr<float>(),
                    N_inter, K, num_k_tiles, num_h_tiles,
                    w13_scale_n_blocks, w13_scale_k_stride,
                    max_m_tiles, grid_n_w13,
                    use_softcap, gate_softcap, up_softcap,
                    aligned_xb, aligned_w13);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Release x_bucket buffers before allocating out_f32
    x_bucket_fp16 = torch::Tensor();
    s_x_bucket = torch::Tensor();

    torch::Tensor out_f32_buf;
    float* out_f32_ptr = nullptr;
    if (out_dtype_code == OUT_FP32_CODE) {
        out_f32_ptr = static_cast<float*>(out_ptr);
    } else {
        out_f32_buf = torch::empty({static_cast<int64_t>(M), static_cast<int64_t>(K)}, f32_opts);
        out_f32_ptr = out_f32_buf.data_ptr<float>();
    }
    AT_CUDA_CHECK(cudaMemsetAsync(out_f32_ptr, 0, static_cast<size_t>(M) * K * sizeof(float), stream));

    if (!use_bm64) {
        const int grid_k_w2 = (K + 63) / 64;
        const int64_t ctas_w2_64 = static_cast<int64_t>(max_m_tiles) * grid_k_w2;
        TORCH_CHECK(ctas_w2_64 <= 2147483647LL, "moe_grouped_w2 CTA grid exceeds CUDA maxGridSize.x");
        constexpr size_t smem_w2_s =
            sizeof(half) * (2 * 16 * BK + 2 * 64 * BK) + sizeof(float) * (2 * 64 + 2 * 16) +
            (IS_MXFP8 ? static_cast<size_t>(64 * 16) : 0);
        moe_grouped_w2_kernel<16, 64, 16, 16, 128, 3, IS_MXFP8>
            <<<static_cast<unsigned int>(ctas_w2_64), 128, smem_w2_s, stream>>>(
                reinterpret_cast<const half*>(h_fp16.data_ptr<at::Half>()),
                s_h.data_ptr<float>(),
                w2_u8, w2_scale, d_num_m_tiles, tile_info,
                sorted_token_id, sorted_weight.data_ptr<float>(),
                out_f32_ptr,
                K, N_inter, num_h_tiles,
                w2_scale_k_blocks, w2_scale_n_stride,
                max_m_tiles, grid_k_w2,
                aligned_h, aligned_w2);
    } else {
        const int grid_k_w2 = (K + 127) / 128;
        const int64_t ctas_w2_64 = static_cast<int64_t>(max_m_tiles) * grid_k_w2;
        TORCH_CHECK(ctas_w2_64 <= 2147483647LL, "moe_grouped_w2 CTA grid exceeds CUDA maxGridSize.x");
        constexpr size_t smem_w2_l =
            sizeof(half) * (2 * 64 * BK + 2 * 128 * BK) + sizeof(float) * (2 * 128 + 2 * 64) +
            (IS_MXFP8 ? static_cast<size_t>(128 * 16) : 0);
        moe_grouped_w2_kernel<64, 128, 32, 32, 256, 2, IS_MXFP8>
            <<<static_cast<unsigned int>(ctas_w2_64), 256, smem_w2_l, stream>>>(
                reinterpret_cast<const half*>(h_fp16.data_ptr<at::Half>()),
                s_h.data_ptr<float>(),
                w2_u8, w2_scale, d_num_m_tiles, tile_info,
                sorted_token_id, sorted_weight.data_ptr<float>(),
                out_f32_ptr,
                K, N_inter, num_h_tiles,
                w2_scale_k_blocks, w2_scale_n_stride,
                max_m_tiles, grid_k_w2,
                aligned_h, aligned_w2);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (out_dtype_code != OUT_FP32_CODE) {
        const size_t total = static_cast<size_t>(M) * K;
        const unsigned int blocks = static_cast<unsigned int>(((total + 1) / 2 + 255) / 256);
        cast_f32_to_out_kernel<<<blocks, 256, 0, stream>>>(out_f32_ptr, out_ptr, total, out_dtype_code);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

} // namespace

torch::Tensor turing_mxfp8_gemm_ext(
    const torch::Tensor& a,
    const torch::Tensor& w_fp8,
    const torch::Tensor& scale_e8m0,
    const c10::optional<torch::Tensor>& bias_opt,
    const std::string& mode,
    const std::string& out_dtype) {

    TORCH_CHECK(a.is_cuda() && w_fp8.is_cuda() && scale_e8m0.is_cuda(),
                "a, w_fp8, and scale_e8m0 must be CUDA tensors");
    TORCH_CHECK(a.device() == w_fp8.device() && a.device() == scale_e8m0.device(),
                "a, w_fp8, and scale_e8m0 must be on the same CUDA device");
    TORCH_CHECK(a.dim() == 2 && w_fp8.dim() == 2 && scale_e8m0.dim() == 2,
                "a, w_fp8, and scale_e8m0 must be 2D tensors");
    TORCH_CHECK(a.is_contiguous() && w_fp8.is_contiguous() && scale_e8m0.is_contiguous(),
                "a, w_fp8, and scale_e8m0 must be contiguous");
    TORCH_CHECK(scale_e8m0.scalar_type() == at::kByte,
                "scale_e8m0 must be uint8 (or viewed as uint8)");

    int a_mode = A_BF16;
    if (a.scalar_type() == at::kHalf) {
        a_mode = A_FP16;
    } else if (a.scalar_type() == at::kBFloat16) {
        a_mode = A_BF16;
    } else {
        TORCH_CHECK(false, "a must have dtype float16 or bfloat16");
    }

    bool is_b_e5m2 = false;
    TORCH_CHECK(is_fp8_type(w_fp8.scalar_type(), is_b_e5m2),
                "w_fp8 must have dtype float8_e4m3fn or float8_e5m2");

    const int64_t M64 = a.size(0);
    const int64_t K64 = a.size(1);
    const int64_t N64 = w_fp8.size(0);
    TORCH_CHECK(w_fp8.size(1) == K64, "inner K dimension mismatch between a and w_fp8");
    TORCH_CHECK(M64 >= 1 && M64 <= MAX_DIM && N64 >= 1 && N64 <= MAX_DIM && K64 >= 1 && K64 <= MAX_DIM,
                "M, N, K must be within [1, 2^30]");

    const int64_t scale_stride64 = (K64 + 31) / 32;
    TORCH_CHECK(scale_e8m0.size(0) == N64 && scale_e8m0.size(1) == scale_stride64,
                "scale_e8m0 shape must be [N, ceil(K/32)]");

    const float* bias_ptr = nullptr;
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda() && bias_opt->device() == a.device() &&
                    bias_opt->is_contiguous() && bias_opt->scalar_type() == at::kFloat &&
                    bias_opt->numel() == N64,
                    "bias_opt must be contiguous CUDA float32 of length N");
        bias_ptr = bias_opt->data_ptr<float>();
    }

    at::ScalarType out_st = at::kBFloat16;
    const int out_dtype_code = parse_out_dtype(out_dtype, out_st);
    TORCH_CHECK(mode == "auto" || mode == "gemv" || mode == "hmma" || mode == "fused",
                "mode must be 'auto', 'gemv', 'hmma', or 'fused'");

    c10::cuda::CUDAGuard device_guard(a.device());
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5),
                "turing_mxfp8_gemm requires SM 7.5 or newer");

    auto out_c = torch::empty({M64, N64}, a.options().dtype(out_st));
    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);
    const int scale_stride = static_cast<int>(scale_stride64);

    const uint16_t* a_ptr = static_cast<const uint16_t*>(a.data_ptr());
    const uint8_t* w_ptr = static_cast<const uint8_t*>(w_fp8.data_ptr());
    const uint8_t* s_ptr = scale_e8m0.data_ptr<uint8_t>();
    const bool aligned_a = ((reinterpret_cast<uintptr_t>(a_ptr) % 16u) == 0u) && ((K % 8) == 0);
    const bool aligned_w = ((reinterpret_cast<uintptr_t>(w_ptr) % 16u) == 0u) && ((K % 16) == 0);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto f32_opts = a.options().dtype(at::kFloat);

    const bool use_gemv = (mode == "gemv") ? (M <= 8) : (mode == "auto" && M == 1);
    if (use_gemv) {
        if (a_mode == A_FP16) {
            launch_mxfp8_gemv<A_FP16>(
                a_ptr, w_ptr, s_ptr, bias_ptr, out_c.data_ptr(),
                M, N, K, scale_stride, is_b_e5m2, aligned_a, aligned_w, out_dtype_code, f32_opts, stream);
        } else {
            launch_mxfp8_gemv<A_BF16>(
                a_ptr, w_ptr, s_ptr, bias_ptr, out_c.data_ptr(),
                M, N, K, scale_stride, is_b_e5m2, aligned_a, aligned_w, out_dtype_code, f32_opts, stream);
        }
        return out_c;
    }

    if (a_mode == A_FP16) {
        dispatch_mxfp8_tc<A_FP16>(
            a_ptr, w_ptr, s_ptr, bias_ptr, out_c.data_ptr(),
            M, N, K, scale_stride, is_b_e5m2, aligned_a, aligned_w, out_dtype_code, f32_opts, stream);
    } else {
        dispatch_mxfp8_tc<A_BF16>(
            a_ptr, w_ptr, s_ptr, bias_ptr, out_c.data_ptr(),
            M, N, K, scale_stride, is_b_e5m2, aligned_a, aligned_w, out_dtype_code, f32_opts, stream);
    }
    return out_c;
}

torch::Tensor turing_fp8_moe_ext(
    const torch::Tensor& x,
    const torch::Tensor& w13_fp8,
    const torch::Tensor& w13_scale,
    const torch::Tensor& w2_fp8,
    const torch::Tensor& w2_scale,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    bool is_mxfp8,
    bool interleaved,
    bool use_softcap,
    double gate_softcap_d,
    double up_softcap_d,
    const std::string& mode,
    const std::string& out_dtype) {

    TORCH_CHECK(x.is_cuda() && w13_fp8.is_cuda() && w13_scale.is_cuda() &&
                w2_fp8.is_cuda() && w2_scale.is_cuda() &&
                topk_ids.is_cuda() && topk_weights.is_cuda(),
                "All MoE tensors must be CUDA tensors");
    const auto dev = x.device();
    TORCH_CHECK(w13_fp8.device() == dev && w13_scale.device() == dev &&
                w2_fp8.device() == dev && w2_scale.device() == dev &&
                topk_ids.device() == dev && topk_weights.device() == dev,
                "All MoE tensors must be on the same CUDA device");
    TORCH_CHECK(x.is_contiguous() && w13_fp8.is_contiguous() && w13_scale.is_contiguous() &&
                w2_fp8.is_contiguous() && w2_scale.is_contiguous() &&
                topk_ids.is_contiguous() && topk_weights.is_contiguous(),
                "All MoE tensors must be contiguous");

    TORCH_CHECK(x.dim() == 2 && topk_ids.dim() == 2 && topk_weights.dim() == 2,
                "x, topk_ids, and topk_weights must be 2D in turing_fp8_moe_ext");
    TORCH_CHECK(w13_fp8.dim() == 3 && w2_fp8.dim() == 3 && w13_scale.dim() == 3 && w2_scale.dim() == 3,
                "w13_fp8, w2_fp8, w13_scale, and w2_scale must be 3D expert tensors");

    int a_mode = A_BF16;
    if (x.scalar_type() == at::kHalf) {
        a_mode = A_FP16;
    } else if (x.scalar_type() == at::kBFloat16) {
        a_mode = A_BF16;
    } else {
        TORCH_CHECK(false, "x must have dtype float16 or bfloat16");
    }

    TORCH_CHECK(w13_fp8.scalar_type() == at::kFloat8_e4m3fn && w2_fp8.scalar_type() == at::kFloat8_e4m3fn,
                "w13_fp8 and w2_fp8 must have dtype float8_e4m3fn");

    bool ids_is_i64 = false;
    if (topk_ids.scalar_type() == at::kInt) {
        ids_is_i64 = false;
    } else if (topk_ids.scalar_type() == at::kLong) {
        ids_is_i64 = true;
    } else {
        TORCH_CHECK(false, "topk_ids must have dtype int32 or int64");
    }

    int w_dtype_code = W_DTYPE_FP32;
    if (topk_weights.scalar_type() == at::kFloat) {
        w_dtype_code = W_DTYPE_FP32;
    } else if (topk_weights.scalar_type() == at::kBFloat16) {
        w_dtype_code = W_DTYPE_BF16;
    } else if (topk_weights.scalar_type() == at::kHalf) {
        w_dtype_code = W_DTYPE_FP16;
    } else {
        TORCH_CHECK(false, "topk_weights must have dtype float32, bfloat16, or float16");
    }

    const int64_t M64 = x.size(0);
    const int64_t K64 = x.size(1);
    const int64_t top_k64 = topk_ids.size(1);
    const int64_t E64 = w13_fp8.size(0);
    const int64_t two_n_inter64 = w13_fp8.size(1);
    TORCH_CHECK((two_n_inter64 % 2) == 0 && two_n_inter64 >= 2,
                "w13_fp8 dim 1 must be even (2 * N_inter)");
    const int64_t N_inter64 = two_n_inter64 / 2;

    TORCH_CHECK(topk_ids.size(0) == M64 && topk_weights.size(0) == M64 && topk_weights.size(1) == top_k64,
                "topk_ids and topk_weights must have shape [M, top_k]");
    TORCH_CHECK(w13_fp8.size(2) == K64, "w13_fp8 shape must be [E, 2 * N_inter, K]");
    TORCH_CHECK(w2_fp8.size(0) == E64 && w2_fp8.size(1) == K64 && w2_fp8.size(2) == N_inter64,
                "w2_fp8 shape must be [E, K, N_inter]");
    TORCH_CHECK(E64 >= 1 && K64 >= 1 && N_inter64 >= 1 && M64 >= 0 && top_k64 >= 0,
                "Invalid MoE dimensions");

    int w13_scale_n_blocks = 0;
    int w13_scale_k_stride = 0;
    int w2_scale_k_blocks = 0;
    int w2_scale_n_stride = 0;

    if (is_mxfp8) {
        TORCH_CHECK(w13_scale.scalar_type() == at::kByte && w2_scale.scalar_type() == at::kByte,
                    "MXFP8 scales must be uint8");
        const int64_t exp_w13_ks = (K64 + 31) / 32;
        const int64_t exp_w2_ns = (N_inter64 + 31) / 32;
        TORCH_CHECK(w13_scale.size(0) == E64 && w13_scale.size(1) == two_n_inter64 && w13_scale.size(2) == exp_w13_ks,
                    "w13_scale_e8m0 must have shape [E, 2 * N_inter, ceil(K/32)]");
        TORCH_CHECK(w2_scale.size(0) == E64 && w2_scale.size(1) == K64 && w2_scale.size(2) == exp_w2_ns,
                    "w2_scale_e8m0 must have shape [E, K, ceil(N_inter/32)]");
        w13_scale_n_blocks = static_cast<int>(two_n_inter64);
        w13_scale_k_stride = static_cast<int>(exp_w13_ks);
        w2_scale_k_blocks = static_cast<int>(K64);
        w2_scale_n_stride = static_cast<int>(exp_w2_ns);
    } else {
        TORCH_CHECK(w13_scale.scalar_type() == at::kFloat && w2_scale.scalar_type() == at::kFloat,
                    "Block-128 scales must be float32");
        const int64_t exp_w13_nb = (two_n_inter64 + 127) / 128;
        const int64_t exp_w13_kb = (K64 + 127) / 128;
        const int64_t exp_w2_kb = (K64 + 127) / 128;
        const int64_t exp_w2_nb = (N_inter64 + 127) / 128;
        TORCH_CHECK(w13_scale.size(0) == E64 && w13_scale.size(1) == exp_w13_nb && w13_scale.size(2) == exp_w13_kb,
                    "w13_scale_inv must have shape [E, ceil(2*N_inter/128), ceil(K/128)]");
        TORCH_CHECK(w2_scale.size(0) == E64 && w2_scale.size(1) == exp_w2_kb && w2_scale.size(2) == exp_w2_nb,
                    "w2_scale_inv must have shape [E, ceil(K/128), ceil(N_inter/128)]");
        w13_scale_n_blocks = static_cast<int>(exp_w13_nb);
        w13_scale_k_stride = static_cast<int>(exp_w13_kb);
        w2_scale_k_blocks = static_cast<int>(exp_w2_kb);
        w2_scale_n_stride = static_cast<int>(exp_w2_nb);
    }

    at::ScalarType out_st = at::kBFloat16;
    const int out_dtype_code = parse_out_dtype(out_dtype, out_st);
    TORCH_CHECK(mode == "auto" || mode == "decode" || mode == "decode_det" ||
                mode == "decode_atomic" || mode == "prefill",
                "mode must be 'auto', 'decode', 'decode_det', 'decode_atomic', or 'prefill'");

    c10::cuda::CUDAGuard device_guard(dev);
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5),
                "turing_fp8_moe requires SM 7.5 or newer");

    if (M64 == 0 || top_k64 == 0) {
        return torch::zeros({M64, K64}, x.options().dtype(out_st));
    }

    auto out = torch::empty({M64, K64}, x.options().dtype(out_st));
    const int E = static_cast<int>(E64);
    const int M = static_cast<int>(M64);
    const int top_k = static_cast<int>(top_k64);
    const int N_inter = static_cast<int>(N_inter64);
    const int K = static_cast<int>(K64);
    const float gate_softcap = static_cast<float>(gate_softcap_d);
    const float up_softcap = static_cast<float>(up_softcap_d);

    const uint16_t* x_ptr = static_cast<const uint16_t*>(x.data_ptr());
    const uint8_t* w13_ptr = static_cast<const uint8_t*>(w13_fp8.data_ptr());
    const void* s13_ptr = w13_scale.data_ptr();
    const uint8_t* w2_ptr = static_cast<const uint8_t*>(w2_fp8.data_ptr());
    const void* s2_ptr = w2_scale.data_ptr();
    const void* ids_ptr = topk_ids.data_ptr();
    const void* weights_ptr = topk_weights.data_ptr();

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto f32_opts = x.options().dtype(at::kFloat);

    const bool use_decode = (mode == "decode" || mode == "decode_det" || mode == "decode_atomic") ||
                            (mode == "auto" && M <= 8);
    // Default w2 decode variant: 2-launch parallel-warp deterministic CTA reduction (both exposed for head-to-head ABBA)
    const bool use_atomic_w2 = (mode == "decode_atomic");

    if (use_decode) {
        if (is_mxfp8) {
            if (a_mode == A_FP16) {
                run_moe_decode_regime<true, A_FP16>(
                    x_ptr, w13_ptr, s13_ptr, w2_ptr, s2_ptr, ids_ptr, weights_ptr, out.data_ptr(),
                    E, M, top_k, N_inter, K,
                    w13_scale_n_blocks, w13_scale_k_stride, w2_scale_k_blocks, w2_scale_n_stride,
                    ids_is_i64, w_dtype_code, interleaved, use_softcap, gate_softcap, up_softcap,
                    use_atomic_w2, out_dtype_code, f32_opts, stream);
            } else {
                run_moe_decode_regime<true, A_BF16>(
                    x_ptr, w13_ptr, s13_ptr, w2_ptr, s2_ptr, ids_ptr, weights_ptr, out.data_ptr(),
                    E, M, top_k, N_inter, K,
                    w13_scale_n_blocks, w13_scale_k_stride, w2_scale_k_blocks, w2_scale_n_stride,
                    ids_is_i64, w_dtype_code, interleaved, use_softcap, gate_softcap, up_softcap,
                    use_atomic_w2, out_dtype_code, f32_opts, stream);
            }
        } else {
            if (a_mode == A_FP16) {
                run_moe_decode_regime<false, A_FP16>(
                    x_ptr, w13_ptr, s13_ptr, w2_ptr, s2_ptr, ids_ptr, weights_ptr, out.data_ptr(),
                    E, M, top_k, N_inter, K,
                    w13_scale_n_blocks, w13_scale_k_stride, w2_scale_k_blocks, w2_scale_n_stride,
                    ids_is_i64, w_dtype_code, interleaved, use_softcap, gate_softcap, up_softcap,
                    use_atomic_w2, out_dtype_code, f32_opts, stream);
            } else {
                run_moe_decode_regime<false, A_BF16>(
                    x_ptr, w13_ptr, s13_ptr, w2_ptr, s2_ptr, ids_ptr, weights_ptr, out.data_ptr(),
                    E, M, top_k, N_inter, K,
                    w13_scale_n_blocks, w13_scale_k_stride, w2_scale_k_blocks, w2_scale_n_stride,
                    ids_is_i64, w_dtype_code, interleaved, use_softcap, gate_softcap, up_softcap,
                    use_atomic_w2, out_dtype_code, f32_opts, stream);
            }
        }
        return out;
    }

    if (is_mxfp8) {
        if (a_mode == A_FP16) {
            run_moe_prefill_regime<true, A_FP16>(
                x_ptr, w13_ptr, s13_ptr, w2_ptr, s2_ptr, ids_ptr, weights_ptr, out.data_ptr(),
                E, M, top_k, N_inter, K,
                w13_scale_n_blocks, w13_scale_k_stride, w2_scale_k_blocks, w2_scale_n_stride,
                ids_is_i64, w_dtype_code, interleaved, use_softcap, gate_softcap, up_softcap,
                out_dtype_code, x.options(), stream);
        } else {
            run_moe_prefill_regime<true, A_BF16>(
                x_ptr, w13_ptr, s13_ptr, w2_ptr, s2_ptr, ids_ptr, weights_ptr, out.data_ptr(),
                E, M, top_k, N_inter, K,
                w13_scale_n_blocks, w13_scale_k_stride, w2_scale_k_blocks, w2_scale_n_stride,
                ids_is_i64, w_dtype_code, interleaved, use_softcap, gate_softcap, up_softcap,
                out_dtype_code, x.options(), stream);
        }
    } else {
        if (a_mode == A_FP16) {
            run_moe_prefill_regime<false, A_FP16>(
                x_ptr, w13_ptr, s13_ptr, w2_ptr, s2_ptr, ids_ptr, weights_ptr, out.data_ptr(),
                E, M, top_k, N_inter, K,
                w13_scale_n_blocks, w13_scale_k_stride, w2_scale_k_blocks, w2_scale_n_stride,
                ids_is_i64, w_dtype_code, interleaved, use_softcap, gate_softcap, up_softcap,
                out_dtype_code, x.options(), stream);
        } else {
            run_moe_prefill_regime<false, A_BF16>(
                x_ptr, w13_ptr, s13_ptr, w2_ptr, s2_ptr, ids_ptr, weights_ptr, out.data_ptr(),
                E, M, top_k, N_inter, K,
                w13_scale_n_blocks, w13_scale_k_stride, w2_scale_k_blocks, w2_scale_n_stride,
                ids_is_i64, w_dtype_code, interleaved, use_softcap, gate_softcap, up_softcap,
                out_dtype_code, x.options(), stream);
        }
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "turing_fp8_gemm_ext",
        &turing_fp8_gemm_ext,
        py::arg("a"),
        py::arg("b"),
        py::arg("scale_a_opt"),
        py::arg("scale_b_opt"),
        py::arg("alpha_a_d"),
        py::arg("alpha_b_d"),
        py::arg("bias_opt"),
        py::arg("transpose_b"),
        py::arg("mode"),
        py::arg("out_dtype"),
        py::arg("res_opt") = c10::nullopt,
        "SM 7.5 lossless register-unpack FP8 Tensor Core GEMM");
    m.def(
        "turing_fp8_block128_gemm_ext",
        &turing_fp8_block128_gemm_ext,
        py::arg("a"),
        py::arg("b"),
        py::arg("scale_a_opt"),
        py::arg("alpha_a_d"),
        py::arg("a_scale_mode_i64"),
        py::arg("scale_b"),
        py::arg("b_is_2d_128"),
        py::arg("bias_opt"),
        py::arg("transpose_b"),
        py::arg("mode"),
        py::arg("out_dtype"),
        py::arg("res_opt") = c10::nullopt,
        "SM 7.5 block-128 scaled FP8 Tensor Core GEMM");
    m.def("unpack_fp8_to_fp16", &unpack_fp8_to_fp16, "Fast vectorized SWAR FP8 (E4M3/E5M2) -> FP16 unpack");
    m.def("turing_fp8_qkv_cublas_prepacked_x_ext", &turing_fp8_qkv_cublas_prepacked_x_ext, "SM 7.5 FP8 fused QKV cuBLAS path from pre-packed (x_fp16, s_x)");
    m.def("turing_fp8_gate_up_swiglu_pack_cublas_prepacked_x_ext", &turing_fp8_gate_up_swiglu_pack_cublas_prepacked_x_ext, "SM 7.5 FP8 fused Gate+Up + SwiGLU + 2^E pack");
    m.def(
        "turing_mxfp8_gemm_ext",
        &turing_mxfp8_gemm_ext,
        py::arg("a"),
        py::arg("w_fp8"),
        py::arg("scale_e8m0"),
        py::arg("bias_opt"),
        py::arg("mode"),
        py::arg("out_dtype"),
        "SM 7.5 zero-dequant OCP MXFP8 (E4M3 + per-32 UE8M0) Tensor Core GEMM");
    m.def(
        "turing_fp8_moe_ext",
        &turing_fp8_moe_ext,
        py::arg("x"),
        py::arg("w13_fp8"),
        py::arg("w13_scale"),
        py::arg("w2_fp8"),
        py::arg("w2_scale"),
        py::arg("topk_ids"),
        py::arg("topk_weights"),
        py::arg("is_mxfp8"),
        py::arg("interleaved"),
        py::arg("use_softcap"),
        py::arg("gate_softcap_d"),
        py::arg("up_softcap_d"),
        py::arg("mode"),
        py::arg("out_dtype"),
        "SM 7.5 zero-sync Top-K Grouped MXFP8 / Block-128 FP8 MoE");
}
