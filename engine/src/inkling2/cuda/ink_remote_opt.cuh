// engine/src/inkling2/cuda/ink_remote_opt.cuh
// Remote-stage CUDA optimization kernels for Inkling-2-Mini (opt-in on remote_role != None):
//   - Exact-weight INT8 DP4A S6_K GEMV + softcap for M=1..16 unembed (SQ-15 / SQ-10)
//     Uses exact algebraic identity: (q_u - 31.5) * eff = (2*q_u - 63) * (0.5 * eff), where 2*q_u - 63 in [-63, 63] fits losslessly in int8.
//   - Per-64-element group activation quantization matching S6_K sub-scale boundaries -> full X[M, 2304] fits in SMEM with ZERO inner __syncthreads()!
//   - FP32 reference S6_K fallback retained (STRATA_INK_NO_S6K_DP4A=1).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>
#include "ink_cuda.cuh"

namespace strata::ink {

// Quantize X [M, 2304] FP32 -> per-64-element group int8_t [M, 2304] + float scales [M, 36].
// 1 warp (32 lanes) per 64-element group, zero __syncthreads(), 100% coalesced.
__global__ void __launch_bounds__(32) k_ink_quant_x_g64_i8(
    const float* __restrict__ X,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_sc,
    int M) {
    const int gid  = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    const int m    = gid / 36;
    const int grp  = gid - m * 36;
    if (m >= M) return;

    const size_t base = (size_t)m * kInkHidden + (size_t)grp * 64u;
    const float a = X[base + lane];
    const float b = X[base + lane + 32];
    float am = fmaxf(fabsf(a), fabsf(b));
    am = warp_max(am);
    const float sc  = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    out_q[base + lane]      = (int8_t)max(-127, min(127, __float2int_rn(a * inv)));
    out_q[base + lane + 32] = (int8_t)max(-127, min(127, __float2int_rn(b * inv)));
    if (lane == 0) out_sc[(size_t)m * 36u + grp] = sc;
}

// Exact-weight DP4A S6_K GEMV + softcap for M in [1..MAX_M] (MAX_M in {1, 4, 8, 16}).
// Full quantized X[MAX_M, 2304] (int8x4) + scales[MAX_M, 36] staged ONCE in SMEM -> ZERO inner syncs!
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_gemv_s6k_dp4a(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ Xq4,   // [M, 576] packed int8x4
    const float* __restrict__ Xsc,     // [M, 36] per-64-elem scales
    float* __restrict__ Y,
    int M,
    int V,
    float cap) {
    constexpr int kK4 = kInkHidden >> 2; // 576
    __shared__ int32_t s_xq[MAX_M][kK4];
    __shared__ float   s_xsc[MAX_M][36];

    const int tid = threadIdx.x;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const int32_t* src4 = Xq4 + (size_t)m * kK4;
            for (int i = tid; i < kK4; i += 256) s_xq[m][i] = src4[i];
            if (tid < 36) s_xsc[m][tid] = Xsc[(size_t)m * 36u + tid];
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= V) return;

    constexpr int kNsb = kInkHidden >> 8; // 9
    constexpr int kSB  = ink_sb_bytes(FMT_S6_K); // 198
    const uint8_t* rptr = W + (size_t)row * kNsb * kSB;
    const int g = lane >> 3;
    const int g_shift = g * 8;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

#pragma unroll 1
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
        const float eff_half = 0.5f * f16_to_f32((uint16_t)d_bits) * ((float)((sc4 >> g_shift) & 0xFFu) * (1.0f / 255.0f));

        const uint16_t* pl16 = reinterpret_cast<const uint16_t*>(blk + 6);
        const uint32_t lo0 = (uint32_t)pl16[lane * 2 + 0];
        const uint32_t lo1 = (uint32_t)pl16[lane * 2 + 1];
        const uint32_t hi0 = (uint32_t)pl16[64 + lane];

        const uint32_t q0 = ( lo0        & 0xFu) | (( hi0        & 3u) << 4);
        const uint32_t q1 = ((lo0 >>  4) & 0xFu) | (((hi0 >>  2) & 3u) << 4);
        const uint32_t q2 = ((lo0 >>  8) & 0xFu) | (((hi0 >>  4) & 3u) << 4);
        const uint32_t q3 = ((lo0 >> 12) & 0xFu) | (((hi0 >>  6) & 3u) << 4);
        const uint32_t q4 = ( lo1        & 0xFu) | (((hi0 >>  8) & 3u) << 4);
        const uint32_t q5 = ((lo1 >>  4) & 0xFu) | (((hi0 >> 10) & 3u) << 4);
        const uint32_t q6 = ((lo1 >>  8) & 0xFu) | (((hi0 >> 12) & 3u) << 4);
        const uint32_t q7 = ((lo1 >> 12) & 0xFu) | (((hi0 >> 14) & 3u) << 4);

        const int32_t w4_a = (int32_t)(
              ((2u * q0 - 63u) & 0xFFu)
            | (((2u * q1 - 63u) & 0xFFu) << 8)
            | (((2u * q2 - 63u) & 0xFFu) << 16)
            | (((2u * q3 - 63u) & 0xFFu) << 24));
        const int32_t w4_b = (int32_t)(
              ((2u * q4 - 63u) & 0xFFu)
            | (((2u * q5 - 63u) & 0xFFu) << 8)
            | (((2u * q6 - 63u) & 0xFFu) << 16)
            | (((2u * q7 - 63u) & 0xFFu) << 24));

        const int grp = (s << 2) + g;
        const int i4  = (s << 6) + (lane << 1);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                int32_t id = __dp4a(w4_a, s_xq[m][i4 + 0], 0);
                id         = __dp4a(w4_b, s_xq[m][i4 + 1], id);
                acc[m] = fmaf((float)id, eff_half * s_xsc[m][grp], acc[m]);
            }
        }
    }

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

// FP32 exact fallback S6_K unembed GEMV (M=1 and batched)
__global__ void __launch_bounds__(256, 4) k_ink_gemv_s6k_m1(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int V,
    float cap) {
    __shared__ alignas(16) float s_x[kInkHidden];
    const int tid = threadIdx.x;
    const float4* x4 = reinterpret_cast<const float4*>(X);
    float4* sx4      = reinterpret_cast<float4*>(s_x);
    for (int d4 = tid; d4 < (kInkHidden >> 2); d4 += 256) sx4[d4] = x4[d4];
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= V) return;

    constexpr int kNsb = kInkHidden >> 8;
    constexpr int kSB  = ink_sb_bytes(FMT_S6_K);
    const uint8_t* rptr = W + (size_t)row * kNsb * kSB;
    const int g_shift = (lane >> 3) * 8;

    float acc = 0.0f;
#pragma unroll 1
    for (int s = 0; s < kNsb; ++s) {
        const uint8_t* blk = rptr + s * kSB;
        uint32_t d_bits = 0, sc4 = 0;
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
        const float4 xa = sx4[(s << 6) + (lane << 1) + 0];
        const float4 xb = sx4[(s << 6) + (lane << 1) + 1];

        float dot = 0.0f;
        dot = fmaf((float)(( lo0        & 0xFu) | (( hi0        & 3u) << 4)) - 31.5f, xa.x, dot);
        dot = fmaf((float)(((lo0 >>  4) & 0xFu) | (((hi0 >>  2) & 3u) << 4)) - 31.5f, xa.y, dot);
        dot = fmaf((float)(((lo0 >>  8) & 0xFu) | (((hi0 >>  4) & 3u) << 4)) - 31.5f, xa.z, dot);
        dot = fmaf((float)(((lo0 >> 12) & 0xFu) | (((hi0 >>  6) & 3u) << 4)) - 31.5f, xa.w, dot);
        dot = fmaf((float)(( lo1        & 0xFu) | (((hi0 >>  8) & 3u) << 4)) - 31.5f, xb.x, dot);
        dot = fmaf((float)(((lo1 >>  4) & 0xFu) | (((hi0 >> 10) & 3u) << 4)) - 31.5f, xb.y, dot);
        dot = fmaf((float)(((lo1 >>  8) & 0xFu) | (((hi0 >> 12) & 3u) << 4)) - 31.5f, xb.z, dot);
        dot = fmaf((float)(((lo1 >> 12) & 0xFu) | (((hi0 >> 14) & 3u) << 4)) - 31.5f, xb.w, dot);
        acc = fmaf(dot, eff, acc);
    }

    float v = warp_sum(acc);
    if (lane == 0) {
        if (cap > 0.0f) v = cap * tanhf(v * (1.0f / cap));
        Y[row] = v;
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_gemv_s6k_batched(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M,
    int V,
    float cap) {
    __shared__ alignas(16) float s_x[MAX_M][256];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;
    const bool valid = (row < V);

    constexpr int kNsb = kInkHidden >> 8;
    constexpr int kSB  = ink_sb_bytes(FMT_S6_K);
    const uint8_t* rptr = valid ? (W + (size_t)row * kNsb * kSB) : nullptr;
    const int g_shift = (lane >> 3) * 8;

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
            uint32_t d_bits = 0, sc4 = 0;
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

            const int l2 = lane << 1;
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const float4* sx4 = reinterpret_cast<const float4*>(s_x[m]);
                    const float4 xa = sx4[l2 + 0];
                    const float4 xb = sx4[l2 + 1];
                    float dot = w0 * xa.x;
                    dot = fmaf(w1, xa.y, dot);
                    dot = fmaf(w2, xa.z, dot);
                    dot = fmaf(w3, xa.w, dot);
                    dot = fmaf(w4, xb.x, dot);
                    dot = fmaf(w5, xb.y, dot);
                    dot = fmaf(w6, xb.z, dot);
                    dot = fmaf(w7, xb.w, dot);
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

inline bool ink_remote_s6k_dp4a_enabled() {
    static const bool en = [] {
        const char* e = std::getenv("STRATA_INK_NO_S6K_DP4A");
        return !(e && e[0] == '1');
    }();
    return en;
}

inline bool ink_remote_i8_tc_enabled() {
    static const bool en = [] {
        const char* e = std::getenv("STRATA_INK_NO_I8_TC");
        return !(e && e[0] == '1');
    }();
    return en;
}

inline void ink_remote_unembed_s6k(
    const uint8_t* W,
    const float* X,
    float* Y,
    int8_t* scratch_q,
    float* scratch_sc,
    int sm_cc,
    int M,
    int V,
    float cap,
    cudaStream_t st) {
    const int grid = (V + 7) / 8;
    const bool use_dp4a = ink_remote_s6k_dp4a_enabled() && scratch_q && scratch_sc && (sm_cc == 61 || sm_cc >= 75);
    // Cap DP4A tile at 8 rows (19.6 KB SMEM -> >=2 CTAs/SM, zero register spill; 2x faster than 16-row tile at par=16!)
    const int step = use_dp4a ? 8 : 16;
    for (int m0 = 0; m0 < M; m0 += step) {
        const int mc = (M - m0 < step) ? (M - m0) : step;
        const float* xm = X + (size_t)m0 * kInkHidden;
        float* ym       = Y + (size_t)m0 * V;
        if (use_dp4a) {
            k_ink_quant_x_g64_i8<<<mc * 36, 32, 0, st>>>(xm, scratch_q, scratch_sc, mc);
            const int32_t* xq4 = reinterpret_cast<const int32_t*>(scratch_q);
            if (mc == 1)      k_ink_gemv_s6k_dp4a<1><<<grid, 256, 0, st>>>(W, xq4, scratch_sc, ym, mc, V, cap);
            else if (mc <= 4) k_ink_gemv_s6k_dp4a<4><<<grid, 256, 0, st>>>(W, xq4, scratch_sc, ym, mc, V, cap);
            else              k_ink_gemv_s6k_dp4a<8><<<grid, 256, 0, st>>>(W, xq4, scratch_sc, ym, mc, V, cap);
        } else {
            if (mc == 1)      k_ink_gemv_s6k_m1<<<grid, 256, 0, st>>>(W, xm, ym, V, cap);
            else if (mc <= 4) k_ink_gemv_s6k_batched<4><<<grid, 256, 0, st>>>(W, xm, ym, mc, V, cap);
            else if (mc <= 8) k_ink_gemv_s6k_batched<8><<<grid, 256, 0, st>>>(W, xm, ym, mc, V, cap);
            else              k_ink_gemv_s6k_batched<16><<<grid, 256, 0, st>>>(W, xm, ym, mc, V, cap);
        }
    }
}

} // namespace strata::ink
