// engine/src/inkling2/cuda/ink_remote_opt.cuh
// Remote-stage CUDA optimization kernels for Inkling-2-Mini (active only on remote_role != None):
//   - Default ON (exact FP32 / exact-math):
//       * Direct FP32 S6_K unembed GEMV + softcap for M=1..64 (SQ-15 / SQ-10), bypassing S6_K -> BF16 dequant+GEMM.
//       * Mixed-format (FMT_Q8ROW / FMT_BF16) 3-input 5-projection fused QKV+R+Gate GEMV for M=1..16.
//       Both automatically step aside under STRATA_INK_EXACT=1 for bitwise single-GPU parity.
//   - Opt-in approximate fast paths (default OFF):
//       * STRATA_INK_REMOTE_S6K_DP4A=1: per-64-elem INT8-activation DP4A S6_K unembed GEMV.
//       * STRATA_INK_REMOTE_I8_TC=1:    INT8 Tensor Core Q8_ROW prefill GEMM (M % 4 == 0).
//       * STRATA_INK_REMOTE_CAND=1:     candidate-row top-128 head path on Main.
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
                int32_t id = dp4a_i8(w4_a, s_xq[m][i4 + 0], 0);
                id         = dp4a_i8(w4_b, s_xq[m][i4 + 1], id);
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

// FP32 exact S6_K unembed GEMV (M=1): hoists -31.5*sum(x) per 8-elem slice out of inner loop -> exact FP32!
__global__ void __launch_bounds__(256, 4) k_ink_gemv_s6k_m1(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int V,
    float cap) {
    __shared__ alignas(16) float s_x[kInkHidden];
    __shared__ float s_xsum8[kInkHidden >> 3]; // 288 floats
    const int tid = threadIdx.x;
    const float4* x4 = reinterpret_cast<const float4*>(X);
    float4* sx4      = reinterpret_cast<float4*>(s_x);
    for (int i8 = tid; i8 < (kInkHidden >> 3); i8 += 256) {
        const float4 xa = x4[i8 * 2 + 0];
        const float4 xb = x4[i8 * 2 + 1];
        sx4[i8 * 2 + 0] = xa;
        sx4[i8 * 2 + 1] = xb;
        s_xsum8[i8] = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
    }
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
            d_bits = (uint32_t)__ldg(&h16[0]);
            sc4    = (uint32_t)__ldg(&h16[1]) | ((uint32_t)__ldg(&h16[2]) << 16);
        }
        d_bits = __shfl_sync(0xffffffffu, d_bits, 0);
        sc4    = __shfl_sync(0xffffffffu, sc4, 0);
        const float eff = f16_to_f32((uint16_t)d_bits) * ((float)((sc4 >> g_shift) & 0xFFu) * (1.0f / 255.0f));

        const uint16_t* pl16 = reinterpret_cast<const uint16_t*>(blk + 6);
        const uint32_t lo0 = (uint32_t)__ldg(&pl16[lane * 2 + 0]);
        const uint32_t lo1 = (uint32_t)__ldg(&pl16[lane * 2 + 1]);
        const uint32_t hi0 = (uint32_t)__ldg(&pl16[64 + lane]);
        const int i8 = (s << 5) + lane;
        const float4 xa = sx4[i8 * 2 + 0];
        const float4 xb = sx4[i8 * 2 + 1];

        float dot = -31.5f * s_xsum8[i8];
        dot = fmaf((float)(( lo0        & 0xFu) | (( hi0        & 3u) << 4)), xa.x, dot);
        dot = fmaf((float)(((lo0 >>  4) & 0xFu) | (((hi0 >>  2) & 3u) << 4)), xa.y, dot);
        dot = fmaf((float)(((lo0 >>  8) & 0xFu) | (((hi0 >>  4) & 3u) << 4)), xa.z, dot);
        dot = fmaf((float)(((lo0 >> 12) & 0xFu) | (((hi0 >>  6) & 3u) << 4)), xa.w, dot);
        dot = fmaf((float)(( lo1        & 0xFu) | (((hi0 >>  8) & 3u) << 4)), xb.x, dot);
        dot = fmaf((float)(((lo1 >>  4) & 0xFu) | (((hi0 >> 10) & 3u) << 4)), xb.y, dot);
        dot = fmaf((float)(((lo1 >>  8) & 0xFu) | (((hi0 >> 12) & 3u) << 4)), xb.z, dot);
        dot = fmaf((float)(((lo1 >> 12) & 0xFu) | (((hi0 >> 14) & 3u) << 4)), xb.w, dot);
        acc = fmaf(dot, eff, acc);
    }

    float v = warp_sum(acc);
    if (lane == 0) {
        if (cap > 0.0f) v = cap * tanhf(v * (1.0f / cap));
        Y[row] = v;
    }
}

// Low-sync exact FP32 S6_K batched GEMV:
// MAX_M <= 4: holds all 9 superblocks in SMEM (36.8 KB) -> 1 __syncthreads() total instead of 18!
// MAX_M == 8: holds 5 superblocks per tile (41.0 KB) -> 3 __syncthreads() total instead of 18!
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_gemv_s6k_batched(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M,
    int V,
    float cap) {
    constexpr int kNsb    = kInkHidden >> 8; // 9
    constexpr int kTileSB = (MAX_M <= 4) ? 9 : 5;
    __shared__ alignas(16) float s_x[MAX_M][kTileSB * 256];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;
    const bool valid = (row < V);

    constexpr int kSB  = ink_sb_bytes(FMT_S6_K);
    const uint8_t* rptr = valid ? (W + (size_t)row * kNsb * kSB) : nullptr;
    const int g_shift = (lane >> 3) * 8;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int s0 = 0; s0 < kNsb; s0 += kTileSB) {
        const int nsb = (s0 + kTileSB <= kNsb) ? kTileSB : (kNsb - s0);
        const int n4  = nsb * 64; // float4s per row in this tile
        for (int m = 0; m < M; ++m) {
            const float4* src4 = reinterpret_cast<const float4*>(X + (size_t)m * kInkHidden + (s0 << 8));
            float4* dst4       = reinterpret_cast<float4*>(s_x[m]);
            for (int i = tid; i < n4; i += 256) dst4[i] = src4[i];
        }
        __syncthreads();

        if (valid) {
#pragma unroll 1
            for (int ls = 0; ls < nsb; ++ls) {
                const int s = s0 + ls;
                const uint8_t* blk = rptr + s * kSB;
                uint32_t d_bits = 0, sc4 = 0;
                if (lane == 0) {
                    const uint16_t* h16 = reinterpret_cast<const uint16_t*>(blk);
                    d_bits = (uint32_t)__ldg(&h16[0]);
                    sc4    = (uint32_t)__ldg(&h16[1]) | ((uint32_t)__ldg(&h16[2]) << 16);
                }
                d_bits = __shfl_sync(0xffffffffu, d_bits, 0);
                sc4    = __shfl_sync(0xffffffffu, sc4, 0);
                const float eff = f16_to_f32((uint16_t)d_bits) * ((float)((sc4 >> g_shift) & 0xFFu) * (1.0f / 255.0f));

                const uint16_t* pl16 = reinterpret_cast<const uint16_t*>(blk + 6);
                const uint32_t lo0 = (uint32_t)__ldg(&pl16[lane * 2 + 0]);
                const uint32_t lo1 = (uint32_t)__ldg(&pl16[lane * 2 + 1]);
                const uint32_t hi0 = (uint32_t)__ldg(&pl16[64 + lane]);

                const float w0 = (float)(( lo0        & 0xFu) | (( hi0        & 3u) << 4)) - 31.5f;
                const float w1 = (float)(((lo0 >>  4) & 0xFu) | (((hi0 >>  2) & 3u) << 4)) - 31.5f;
                const float w2 = (float)(((lo0 >>  8) & 0xFu) | (((hi0 >>  4) & 3u) << 4)) - 31.5f;
                const float w3 = (float)(((lo0 >> 12) & 0xFu) | (((hi0 >>  6) & 3u) << 4)) - 31.5f;
                const float w4 = (float)(( lo1        & 0xFu) | (((hi0 >>  8) & 3u) << 4)) - 31.5f;
                const float w5 = (float)(((lo1 >>  4) & 0xFu) | (((hi0 >> 10) & 3u) << 4)) - 31.5f;
                const float w6 = (float)(((lo1 >>  8) & 0xFu) | (((hi0 >> 12) & 3u) << 4)) - 31.5f;
                const float w7 = (float)(((lo1 >> 12) & 0xFu) | (((hi0 >> 14) & 3u) << 4)) - 31.5f;

                const int l2 = (ls << 6) + (lane << 1);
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
        }
        if (s0 + kTileSB < kNsb) __syncthreads();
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

inline bool ink_remote_exact_env() {
    static const bool ex = [] {
        const char* e = std::getenv("STRATA_INK_EXACT");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return ex;
}

inline bool ink_remote_s6k_gemv_enabled() {
    static const bool en = [] {
        if (ink_remote_exact_env()) return false;
        const char* e = std::getenv("STRATA_INK_NO_S6K_GEMV");
        return !(e && e[0] == '1');
    }();
    return en;
}

// Opt-in (default OFF): INT8-activation DP4A S6_K unembed GEMV
inline bool ink_remote_s6k_dp4a_enabled() {
    static const bool en = [] {
        if (ink_remote_exact_env()) return false;
        const char* no = std::getenv("STRATA_INK_NO_S6K_DP4A");
        if (no && no[0] == '1') return false;
        const char* e = std::getenv("STRATA_INK_REMOTE_S6K_DP4A");
        return e && e[0] == '1';
    }();
    return en;
}

// Opt-in (default OFF): INT8 Tensor Core Q8_ROW prefill GEMM (M % 4 == 0)
inline bool ink_remote_i8_tc_enabled() {
    static const bool en = [] {
        if (ink_remote_exact_env()) return false;
        const char* no = std::getenv("STRATA_INK_NO_I8_TC");
        if (no && no[0] == '1') return false;
        const char* e = std::getenv("STRATA_INK_REMOTE_I8_TC");
        return e && e[0] == '1';
    }();
    return en;
}

// Opt-in (default OFF): candidate-row top-128 head path on remote Main
inline bool ink_remote_cand_enabled() {
    static const bool en = [] {
        if (ink_remote_exact_env()) return false;
        const char* e = std::getenv("STRATA_INK_REMOTE_CAND");
        return e && e[0] == '1';
    }();
    return en;
}

// Exact-math mixed-format 5-projection fused QKV+R+Gate GEMV (default ON, bypassed under STRATA_INK_EXACT=1)
inline bool ink_remote_qkv5_enabled() {
    static const bool en = [] {
        if (ink_remote_exact_env()) return false;
        const char* e = std::getenv("STRATA_INK_NO_REMOTE_QKV5");
        return !(e && e[0] == '1');
    }();
    return en;
}

// Exact 2-way pipelined micro-batched decode for B >= 12 (default ON; STRATA_INK_NO_PIPE_DEC=1 disables for A/B)
inline bool ink_remote_pipe_dec_enabled() {
    static const bool en = [] {
        if (ink_remote_exact_env()) return false;
        const char* e = std::getenv("STRATA_INK_NO_PIPE_DEC");
        return !(e && e[0] == '1');
    }();
    return en;
}

// Quantize 1 or 3 input tensors [M, 2304] into consecutive InkQ8_1_G64 buffers [n_in * M, 36] in ONE launch!
__global__ void __launch_bounds__(256) k_ink_remote_quant_q8_1_3x(
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ x2,
    InkQ8_1_G64* __restrict__ out,
    int M,
    int n_in) {
    const int warp = (int)((blockIdx.x * 256u + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    constexpr int kNG = kInkHidden >> 6; // 36
    const int tot = n_in * M * kNG;
    if (warp >= tot) return;
    const int in_id = warp / (M * kNG);
    const int rem   = warp - in_id * (M * kNG);
    const int m     = rem / kNG;
    const int g     = rem - m * kNG;
    const float* src = (in_id == 0) ? x0 : ((in_id == 1) ? x1 : x2);
    const float* xp  = src + (size_t)m * kInkHidden + g * 64;

    const float v0 = xp[2 * lane];
    const float v1 = xp[2 * lane + 1];
    const float am = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
    const float d   = am * (1.0f / 127.0f);
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    const float sv = warp_sum(v0 + v1);

    InkQ8_1_G64& dst = out[warp];
    dst.qs[2 * lane]     = (int8_t)q0;
    dst.qs[2 * lane + 1] = (int8_t)q1;
    if (lane == 0) {
        dst.d = d;
        dst.s = sv;
    }
}

// Mixed-format (FMT_Q8ROW / FMT_BF16) 3-input 5-projection fused QKV+R+Gate GEMV for M=1..16.
// Eliminates SQ-15's mixed-format fusion break AND collapses passes 1-2 (Q+R+Gate, K, V) into 1 launch!
struct InkRemoteQkv5 {
    const uint8_t* W[5];
    float* Y[5];
    int N[5];
    int cumN[6];
    uint8_t fmt[5];    // FMT_Q8ROW or FMT_BF16
    uint8_t in_id[5];  // 0=in_q, 1=in_k, 2=in_v (all 0 when share_qkv)
};

template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_remote_qkv5_fused(
    InkRemoteQkv5 qkv,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ x2,
    const InkQ8_1_G64* __restrict__ xq_all, // [n_in * M, 36] (nullable if no Q8_ROW)
    int M) {
    const int tid  = threadIdx.x;
    const int sub  = tid >> 4;  // 0..7 output rows per CTA
    const int lg   = tid & 15;  // 0..15 lanes per row (16 * 16B = 256B coalesced)
    const int grow0 = blockIdx.x * 8;

    // All N[i] are multiples of 128 -> all 8 rows in this CTA share the exact same projection index `p`!
    int p = -1;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        if (grow0 >= qkv.cumN[i] && grow0 < qkv.cumN[i + 1]) { p = i; break; }
    }
    if (p < 0) return;

    const int lrow  = (grow0 - qkv.cumN[p]) + sub;
    const int Np    = qkv.N[p];
    const bool valid = (lrow < Np);
    const uint8_t* Wp = qkv.W[p];
    float* Yp         = qkv.Y[p];
    const int iid     = (int)qkv.in_id[p];
    const uint8_t fm  = qkv.fmt[p];

    constexpr int GT = (MAX_M <= 8) ? 36 : 18;
    constexpr int KT = (MAX_M == 1) ? 2304 : ((MAX_M <= 8) ? 512 : 256);
    __shared__ union {
        alignas(16) InkQ8_1_G64 xq[MAX_M][GT];
        alignas(16) float       xf[MAX_M][KT];
    } smem;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    if (fm == FMT_Q8ROW) {
        constexpr int kNG = kInkHidden >> 6; // 36
        const InkQ8_1_G64* Xq = xq_all + (size_t)iid * M * kNG;
        const float sc = valid ? reinterpret_cast<const float*>(Wp)[lrow] : 0.0f;
        const uint4* w16 = valid ? reinterpret_cast<const uint4*>(
            reinterpret_cast<const int8_t*>(Wp + (size_t)Np * 4u) + (size_t)lrow * kInkHidden) : nullptr;

        for (int g0 = 0; g0 < kNG; g0 += GT) {
            const int ng = min(GT, kNG - g0);
            const int n4 = ng * 5; // sizeof(InkQ8_1_G64) == 80 == 5 * 16B
            for (int m = 0; m < M; ++m) {
                const uint4* sx = reinterpret_cast<const uint4*>(Xq + (size_t)m * kNG + g0);
                uint4* dx = reinterpret_cast<uint4*>(smem.xq[m]);
                for (int i = tid; i < n4; i += 128) dx[i] = sx[i];
            }
            __syncthreads();
            if (valid) {
                const int n16 = ng * 4;
                const uint4* wt = w16 + g0 * 4;
                for (int k16 = lg; k16 < n16; k16 += 16) {
                    const uint4 wv = wt[k16];
                    const int g    = k16 >> 2;
                    const int sub4 = (k16 & 3) * 16;
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(smem.xq[m][g].qs + sub4);
                            int32_t s = dp4a_i8(wv.x, xv.x, 0);
                            s = dp4a_i8(wv.y, xv.y, s);
                            s = dp4a_i8(wv.z, xv.z, s);
                            s = dp4a_i8(wv.w, xv.w, s);
                            acc[m] = fmaf((float)s, smem.xq[m][g].d, acc[m]);
                        }
                    }
                }
            }
            if (g0 + GT < kNG) __syncthreads();
        }
        if (!valid) return;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float v = acc[m];
#pragma unroll
                for (int o = 8; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
                if (lg == 0) Yp[(size_t)m * Np + lrow] = v * sc;
            }
        }
    } else {
        const float* X = (iid == 0) ? x0 : ((iid == 1) ? x1 : x2);
        const uint4* wr = valid ? reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(Wp) + (size_t)lrow * kInkHidden) : nullptr;
        for (int k0 = 0; k0 < kInkHidden; k0 += KT) {
            const int kl  = min(KT, kInkHidden - k0);
            const int kl4 = kl >> 2;
            for (int m = 0; m < M; ++m) {
                const float4* sx = reinterpret_cast<const float4*>(X + (size_t)m * kInkHidden + k0);
                float4* dx = reinterpret_cast<float4*>(smem.xf[m]);
                for (int i = tid; i < kl4; i += 128) dx[i] = sx[i];
            }
            __syncthreads();
            if (valid) {
                const int kl8 = kl >> 3;
                const uint4* wrt = wr + (k0 >> 3);
                for (int k8 = lg; k8 < kl8; k8 += 16) {
                    const uint4 wv = wrt[k8];
                    const float2 w0 = bf16x2_to_f32x2(wv.x);
                    const float2 w1 = bf16x2_to_f32x2(wv.y);
                    const float2 w2 = bf16x2_to_f32x2(wv.z);
                    const float2 w3 = bf16x2_to_f32x2(wv.w);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            const float4 x_0 = reinterpret_cast<const float4*>(smem.xf[m])[k8 * 2];
                            const float4 x_1 = reinterpret_cast<const float4*>(smem.xf[m])[k8 * 2 + 1];
                            acc[m] = fmaf(w0.x, x_0.x, acc[m]); acc[m] = fmaf(w0.y, x_0.y, acc[m]);
                            acc[m] = fmaf(w1.x, x_0.z, acc[m]); acc[m] = fmaf(w1.y, x_0.w, acc[m]);
                            acc[m] = fmaf(w2.x, x_1.x, acc[m]); acc[m] = fmaf(w2.y, x_1.y, acc[m]);
                            acc[m] = fmaf(w3.x, x_1.z, acc[m]); acc[m] = fmaf(w3.y, x_1.w, acc[m]);
                        }
                    }
                }
            }
            if (k0 + KT < kInkHidden) __syncthreads();
        }
        if (!valid) return;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float v = acc[m];
#pragma unroll
                for (int o = 8; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
                if (lg == 0) Yp[(size_t)m * Np + lrow] = v;
            }
        }
    }
}

inline bool ink_remote_launch_qkv5(
    const InkRemoteQkv5& qkv,
    const float* in_q, const float* in_k, const float* in_v,
    bool share_qkv,
    InkQ8_1_G64* xq_scratch,
    int M,
    cudaStream_t st) {
    bool any_q8 = false;
    for (int i = 0; i < 5; ++i) {
        if (qkv.fmt[i] != FMT_Q8ROW && qkv.fmt[i] != FMT_BF16) return false;
        if ((qkv.N[i] & 7) != 0) return false;
        if (qkv.fmt[i] == FMT_Q8ROW) any_q8 = true;
    }
    if (any_q8) {
        if (!xq_scratch) return false;
        const int n_in = share_qkv ? 1 : 3;
        const int tot_blk = n_in * M * (kInkHidden >> 6);
        k_ink_remote_quant_q8_1_3x<<<(tot_blk + 7) / 8, 256, 0, st>>>(in_q, in_k, in_v, xq_scratch, M, n_in);
    }
    const int grid = (qkv.cumN[5] + 7) / 8;
    if (M == 1)      k_ink_remote_qkv5_fused<1><<<grid, 128, 0, st>>>(qkv, in_q, in_k, in_v, xq_scratch, M);
    else if (M <= 4) k_ink_remote_qkv5_fused<4><<<grid, 128, 0, st>>>(qkv, in_q, in_k, in_v, xq_scratch, M);
    else if (M <= 8) k_ink_remote_qkv5_fused<8><<<grid, 128, 0, st>>>(qkv, in_q, in_k, in_v, xq_scratch, M);
    else             k_ink_remote_qkv5_fused<16><<<grid, 128, 0, st>>>(qkv, in_q, in_k, in_v, xq_scratch, M);
    return true;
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
    // Cap tile at 8 rows for both FP32 (3 syncs in 41 KB SMEM) and DP4A (19.6 KB SMEM) -> zero register spill!
    const int step = 8;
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
            else              k_ink_gemv_s6k_batched<8><<<grid, 256, 0, st>>>(W, xm, ym, mc, V, cap);
        }
    }
}

} // namespace strata::ink
