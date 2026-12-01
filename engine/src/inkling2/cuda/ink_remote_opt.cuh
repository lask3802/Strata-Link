// engine/src/inkling2/cuda/ink_remote_opt.cuh
// Remote-stage CUDA optimization kernels for Inkling-2-Mini (opt-in on remote_role != None):
//   - Fused warp-coalesced S6_K GEMV + softcap for small-M unembed (SQ-15 / SQ-10)
//   - Exact FP32 accumulation, 2-byte aligned LDG.E.U16 coalesced loads, zero scratch writes
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>
#include "ink_cuda.cuh"

namespace strata::ink {

// Fused M=1 S6_K unembed GEMV (+ optional logit softcap).
// Each warp processes 1 output row (8 rows/CTA). Full X[2304] is staged once in SMEM.
// Each lane processes 8 consecutive elements per 256-element superblock:
//   - 32 lanes x 4B lo nibbles = 128B coalesced cache line
//   - 32 lanes x 2B hi 2-bit pairs = 64B coalesced
//   - lane 0 reads 6B superblock header and broadcasts via warp shuffle
__global__ void __launch_bounds__(256) k_ink_gemv_s6k_m1(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int V,
    float cap) {
    __shared__ float s_x[kInkHidden];
    const int tid = threadIdx.x;
    for (int d = tid; d < kInkHidden; d += 256) {
        s_x[d] = X[d];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= V) return;

    constexpr int kNsb = kInkHidden >> 8; // 9
    constexpr int kSB  = ink_sb_bytes(FMT_S6_K); // 198
    const uint8_t* rptr = W + (size_t)row * kNsb * kSB;
    const int g = lane >> 3; // 0..3 (constant for all 8 elements of this lane)
    const int g_shift = g * 8;

    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < kNsb; ++s) {
        const uint8_t* blk = rptr + s * kSB;
        uint32_t d_bits = 0;
        uint32_t sc4 = 0;
        if (lane == 0) {
            const uint16_t* h16 = reinterpret_cast<const uint16_t*>(blk);
            d_bits = (uint32_t)h16[0];
            sc4    = (uint32_t)h16[1] | ((uint32_t)h16[2] << 16);
        }
        d_bits = __shfl_sync(0xffffffffu, d_bits, 0);
        sc4    = __shfl_sync(0xffffffffu, sc4, 0);
        const float eff = f16_to_f32((uint16_t)d_bits) * ((float)((sc4 >> g_shift) & 0xFFu) * (1.0f / 255.0f));

        const uint16_t* pl16 = reinterpret_cast<const uint16_t*>(blk + 6);
        const uint32_t lo0 = (uint32_t)pl16[lane * 2 + 0];
        const uint32_t lo1 = (uint32_t)pl16[lane * 2 + 1];
        const uint32_t hi0 = (uint32_t)pl16[64 + lane];

        const float* xp = s_x + (s << 8) + (lane << 3);
        float dot = 0.0f;
        dot = fmaf((float)(( lo0        & 0xFu) | (( hi0        & 3u) << 4)) - 31.5f, xp[0], dot);
        dot = fmaf((float)(((lo0 >>  4) & 0xFu) | (((hi0 >>  2) & 3u) << 4)) - 31.5f, xp[1], dot);
        dot = fmaf((float)(((lo0 >>  8) & 0xFu) | (((hi0 >>  4) & 3u) << 4)) - 31.5f, xp[2], dot);
        dot = fmaf((float)(((lo0 >> 12) & 0xFu) | (((hi0 >>  6) & 3u) << 4)) - 31.5f, xp[3], dot);
        dot = fmaf((float)(( lo1        & 0xFu) | (((hi0 >>  8) & 3u) << 4)) - 31.5f, xp[4], dot);
        dot = fmaf((float)(((lo1 >>  4) & 0xFu) | (((hi0 >> 10) & 3u) << 4)) - 31.5f, xp[5], dot);
        dot = fmaf((float)(((lo1 >>  8) & 0xFu) | (((hi0 >> 12) & 3u) << 4)) - 31.5f, xp[6], dot);
        dot = fmaf((float)(((lo1 >> 12) & 0xFu) | (((hi0 >> 14) & 3u) << 4)) - 31.5f, xp[7], dot);
        acc = fmaf(dot, eff, acc);
    }

    float v = warp_sum(acc);
    if (lane == 0) {
        if (cap > 0.0f) v = cap * tanhf(v * (1.0f / cap));
        Y[row] = v;
    }
}

// Batched small-M (2..16) S6_K unembed GEMV (+ optional logit softcap).
// Reads W ONCE across all M rows; stages 1 superblock (256 floats) x MAX_M in SMEM.
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_gemv_s6k_batched(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M,
    int V,
    float cap) {
    __shared__ float s_x[MAX_M][256];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;
    const bool valid = (row < V);

    constexpr int kNsb = kInkHidden >> 8; // 9
    constexpr int kSB  = ink_sb_bytes(FMT_S6_K); // 198
    const uint8_t* rptr = valid ? (W + (size_t)row * kNsb * kSB) : nullptr;
    const int g = lane >> 3;
    const int g_shift = g * 8;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int s = 0; s < kNsb; ++s) {
        const int col = (s << 8) + tid;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) s_x[m][tid] = X[(size_t)m * kInkHidden + col];
        }
        __syncthreads();

        if (valid) {
            const uint8_t* blk = rptr + s * kSB;
            uint32_t d_bits = 0;
            uint32_t sc4 = 0;
            if (lane == 0) {
                const uint16_t* h16 = reinterpret_cast<const uint16_t*>(blk);
                d_bits = (uint32_t)h16[0];
                sc4    = (uint32_t)h16[1] | ((uint32_t)h16[2] << 16);
            }
            d_bits = __shfl_sync(0xffffffffu, d_bits, 0);
            sc4    = __shfl_sync(0xffffffffu, sc4, 0);
            const float eff = f16_to_f32((uint16_t)d_bits) * ((float)((sc4 >> g_shift) & 0xFFu) * (1.0f / 255.0f));

            const uint16_t* pl16 = reinterpret_cast<const uint16_t*>(blk + 6);
            const uint32_t lo0 = (uint32_t)pl16[lane * 2 + 0];
            const uint32_t lo1 = (uint32_t)pl16[lane * 2 + 1];
            const uint32_t hi0 = (uint32_t)pl16[64 + lane];

            const float w0 = (float)(( lo0        & 0xFu) | (( hi0        & 3u) << 4)) - 31.5f;
            const float w1 = (float)(((lo0 >>  4) & 0xFu) | (((hi0 >>  2) & 3u) << 4)) - 31.5f;
            const float w2 = (float)(((lo0 >>  8) & 0xFu) | (((hi0 >>  4) & 3u) << 4)) - 31.5f;
            const float w3 = (float)(((lo0 >> 12) & 0xFu) | (((hi0 >>  6) & 3u) << 4)) - 31.5f;
            const float w4 = (float)(( lo1        & 0xFu) | (((hi0 >>  8) & 3u) << 4)) - 31.5f;
            const float w5 = (float)(((lo1 >>  4) & 0xFu) | (((hi0 >> 10) & 3u) << 4)) - 31.5f;
            const float w6 = (float)(((lo1 >>  8) & 0xFu) | (((hi0 >> 12) & 3u) << 4)) - 31.5f;
            const float w7 = (float)(((lo1 >> 12) & 0xFu) | (((hi0 >> 14) & 3u) << 4)) - 31.5f;

            const int l8 = lane << 3;
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const float* xp = &s_x[m][l8];
                    float dot = w0 * xp[0];
                    dot = fmaf(w1, xp[1], dot);
                    dot = fmaf(w2, xp[2], dot);
                    dot = fmaf(w3, xp[3], dot);
                    dot = fmaf(w4, xp[4], dot);
                    dot = fmaf(w5, xp[5], dot);
                    dot = fmaf(w6, xp[6], dot);
                    dot = fmaf(w7, xp[7], dot);
                    acc[m] = fmaf(dot, eff, acc[m]);
                }
            }
        }
        __syncthreads();
    }

    if (valid) {
        const float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float v = warp_sum(acc[m]);
                if (lane == 0) {
                    if (cap > 0.0f) v = cap * tanhf(v * inv_cap);
                    Y[(size_t)m * V + row] = v;
                }
            }
        }
    }
}

inline bool ink_remote_s6k_gemv_enabled() {
    static const bool en = [] {
        const char* e = std::getenv("STRATA_INK_NO_S6K_GEMV");
        return !(e && e[0] == '1');
    }();
    return en;
}

inline void ink_remote_unembed_s6k(
    const uint8_t* W,
    const float* X,
    float* Y,
    int M,
    int V,
    float cap,
    cudaStream_t st) {
    const int grid = (V + 7) / 8;
    for (int m0 = 0; m0 < M; m0 += 16) {
        const int mc = (M - m0 < 16) ? (M - m0) : 16;
        const float* xm = X + (size_t)m0 * kInkHidden;
        float* ym       = Y + (size_t)m0 * V;
        if (mc == 1) {
            k_ink_gemv_s6k_m1<<<grid, 256, 0, st>>>(W, xm, ym, V, cap);
        } else if (mc <= 4) {
            k_ink_gemv_s6k_batched<4><<<grid, 256, 0, st>>>(W, xm, ym, mc, V, cap);
        } else if (mc <= 8) {
            k_ink_gemv_s6k_batched<8><<<grid, 256, 0, st>>>(W, xm, ym, mc, V, cap);
        } else {
            k_ink_gemv_s6k_batched<16><<<grid, 256, 0, st>>>(W, xm, ym, mc, V, cap);
        }
    }
}

} // namespace strata::ink
