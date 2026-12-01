#pragma once
// SM 7.5 (Turing) ATen-Free CUDA Graph ABI:
//   - BumpWorkspace: static pre-allocated GPU scratchpad arena (256B-aligned, 0 dynamic allocs)
//   - DeviceDecodeState: GPU-resident decode metadata (pos, seq_len, lora_scale, active_lora_id)
//   - Shared SM 7.5 PTX Tensor Core / LDSM / numeric helpers (zero libtorch / ATen headers)

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace carbons_graph_abi {

constexpr int MAX_GRAPH_BATCH = 16;
constexpr int UNINIT_SHIFT_SENTINEL = INT_MIN;
constexpr float LOG2E_F32 = 1.44269504088896340736f;

enum class RawDtype : int {
    FP16 = 0,
    BF16 = 1,
    FP32 = 2,
};

struct alignas(64) DeviceDecodeState {
    int32_t pos[MAX_GRAPH_BATCH];       // Current token position per batch slot (0-based; <0 = paused/idle)
    int32_t seq_len[MAX_GRAPH_BATCH];   // Valid KV length per batch slot (= pos[b] + 1 in decode; 0 = paused)
    float   lora_scale;                 // Scalar fallback (0.0f = stock, >0.0f = active LoRA scale)
    int32_t active_lora_id;             // Index into pre-packed VRAM LoRA adapter bank
    int32_t batch_size;                 // Active batch size M (1..MAX_GRAPH_BATCH)
    int32_t slot_offset;                // Base KV slot index for batch lane 0 (default 0)
    int32_t per_slot_lora_mode;         // 0 = scalar lora_scale; 1 = per-slot slot_lora_scale[slot]
    float   slot_lora_scale[4];         // Per-slot LoRA scales for slots 0..3 when per_slot_lora_mode != 0
    int32_t reserved[5];
};

struct BumpWorkspace {
    uint8_t* base = nullptr;
    size_t capacity = 0;
    size_t offset = 0;
    size_t high_water = 0;

    __host__ inline void init(void* ptr, size_t cap_bytes) noexcept {
        base = static_cast<uint8_t*>(ptr);
        capacity = cap_bytes;
        offset = 0;
        high_water = 0;
    }

    __host__ inline void reset() noexcept {
        offset = 0;
    }

    __host__ inline void* alloc_bytes(size_t nbytes) noexcept {
        if (nbytes == 0) {
            return base + offset;
        }
        const size_t aligned = (offset + 255u) & ~size_t(255u);
        if (base == nullptr || aligned + nbytes > capacity) {
            return nullptr;
        }
        offset = aligned + nbytes;
        if (offset > high_water) {
            high_water = offset;
        }
        return base + aligned;
    }

    template <typename T>
    __host__ inline T* alloc(size_t count) noexcept {
        return static_cast<T*>(alloc_bytes(count * sizeof(T)));
    }
};

// ---------------------------------------------------------------------------
// Exact SM 7.5 Device Numeric & PTX Helpers
// ---------------------------------------------------------------------------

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

__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float i32_to_f32_22b(int32_t x) {
    uint32_t bits = static_cast<uint32_t>(x) + 0x4B400000u;
    return __uint_as_float(bits) - 12582912.0f;
}

__device__ __forceinline__ float load_typed_elem_f32(const void* ptr, int dtype, size_t idx) {
    if (ptr == nullptr) {
        return 0.0f;
    }
    if (dtype == 0) {
        return __half2float(__ldg(static_cast<const half*>(ptr) + idx));
    } else if (dtype == 1) {
        return bf16_bits_to_f32(__ldg(static_cast<const uint16_t*>(ptr) + idx));
    } else {
        return __ldg(static_cast<const float*>(ptr) + idx);
    }
}

__device__ __forceinline__ void store_typed_pair_f32(
    void* dst, RawDtype out_t, size_t elem_offset, float v0, float v1) {
    if (out_t == RawDtype::FP32) {
        *reinterpret_cast<float2*>(static_cast<float*>(dst) + elem_offset) = make_float2(v0, v1);
    } else if (out_t == RawDtype::FP16) {
        *reinterpret_cast<__half2*>(static_cast<half*>(dst) + elem_offset) = __floats2half2_rn(v0, v1);
    } else {
        *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(dst) + elem_offset) =
            __floats2bfloat162_rn(v0, v1);
    }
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

}  // namespace carbons_graph_abi
