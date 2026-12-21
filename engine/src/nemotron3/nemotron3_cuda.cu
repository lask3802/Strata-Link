// engine/src/nemotron3/nemotron3_cuda.cu - High-throughput 0-loss CUDA backend for Nemotron Cascade 3 (nemotron_h_moe).
//
// Features:
//   - Layer-range partitioning [layer_begin, layer_end) with optional head omission for two-machine remote-stage
//   - Exact Q8_0 activation quantization + warp-per-row __dp4a Q4_0/Q8_0 GEMV & tiled multi-token prefill GEMM
//     (bit-identical per-token dot product between T=1 decode and T>1 batched prefill; matches CPU/llama.cpp Q4_0xQ8_0)
//   - Device-side fused Top-K MoE router + batched Top-K MoE up/ReLU^2 + fused down/residual accumulation (zero D2H stalls)
//   - Coalesced transposed Mamba-2 SSM state [slot, head, d_state, head_dim] with single-load batched recurrence
//   - Register-resident NoPE GQA attention + direct KV cache projection (zero D2D copies)
//   - GPU-side two-stage argmax (4-byte D2H instead of 512 KiB logits on greedy decode)
//   - GPU Mamba-2 state snapshot / restore for lossless multi-turn prefix reuse
#include "nemotron3_cuda.cuh"
#include "strata/quant/dequant.hpp"
#include "strata/quant/fp16.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace strata::nemotron3 {

namespace {

constexpr int kMaxCudaBatch = 32;

#define N3_CUDA_CHECK(call)                                                                  \
    do {                                                                                     \
        cudaError_t _e = (call);                                                             \
        if (_e != cudaSuccess) {                                                             \
            err = std::string("nemotron3 cuda: ") + cudaGetErrorString(_e);                  \
            return false;                                                                    \
        }                                                                                    \
    } while (0)

struct DevTensor {
    void* ptr = nullptr;
    strata::quant::Type type = strata::quant::Type::F32;
    int64_t ne0 = 0, ne1 = 1, ne2 = 1;
    size_t row_bytes = 0, slice_bytes = 0;
};

// 32-element Q8_0 activation block with exact integer sum_q for zero-loss Q4_0 __dp4a:
//   sum((u_i - 8) * q_i) == sum(u_i * q_i) - 8 * sum(q_i)
struct alignas(4) BlockQ8_0S {
    __half d;
    uint16_t pad;
    int32_t sum_q;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0S) == 40, "BlockQ8_0S size");

__device__ __forceinline__ float d_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float d_relu2(float x) { return x > 0.0f ? x * x : 0.0f; }

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_allreduce_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ int warp_allreduce_sum_int(int v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ int dp4a_s32(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const signed char* pa = reinterpret_cast<const signed char*>(&a);
    const signed char* pb = reinterpret_cast<const signed char*>(&b);
    return c + (int) pa[0] * pb[0] + (int) pa[1] * pb[1] + (int) pa[2] * pb[2] + (int) pa[3] * pb[3];
#endif
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

// Quantize nb blocks of 32 floats into BlockQ8_0S (1 warp per block, 4 warps/CTA).
__global__ void k_quantize_q8_0s(const float* __restrict__ x, BlockQ8_0S* __restrict__ y, int nb) {
    const int b = (int) blockIdx.x * 4 + ((int) threadIdx.x >> 5);
    const int lane = (int) threadIdx.x & 31;
    if (b >= nb) return;
    const float v = x[b * 32 + lane];
    const float amax = warp_allreduce_max(fabsf(v));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = (d > 0.0f) ? __float2int_rn(v * id) : 0;
    q = max(-127, min(127, q));
    const int sum_q = warp_allreduce_sum_int(q);
    y[b].qs[lane] = (int8_t) q;
    if (lane == 0) {
        y[b].d = __float2half_rn(d);
        y[b].pad = 0;
        y[b].sum_q = sum_q;
    }
}

__device__ __forceinline__ float dot_q4_0_q8_block(const uint8_t* __restrict__ blk, const BlockQ8_0S& q8) {
    const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    const float dw = __half2float(__ushort_as_half(d_bits));
    const float dx = __half2float(q8.d);
    const uint32_t w0 = load_u32_unaligned(blk + 2);
    const uint32_t w1 = load_u32_unaligned(blk + 6);
    const uint32_t w2 = load_u32_unaligned(blk + 10);
    const uint32_t w3 = load_u32_unaligned(blk + 14);
    const int* q = reinterpret_cast<const int*>(q8.qs);
    int sumi = 0;
    sumi = dp4a_s32((int) (w0 & 0x0f0f0f0fu), q[0], sumi);
    sumi = dp4a_s32((int) (w1 & 0x0f0f0f0fu), q[1], sumi);
    sumi = dp4a_s32((int) (w2 & 0x0f0f0f0fu), q[2], sumi);
    sumi = dp4a_s32((int) (w3 & 0x0f0f0f0fu), q[3], sumi);
    sumi = dp4a_s32((int) ((w0 >> 4) & 0x0f0f0f0fu), q[4], sumi);
    sumi = dp4a_s32((int) ((w1 >> 4) & 0x0f0f0f0fu), q[5], sumi);
    sumi = dp4a_s32((int) ((w2 >> 4) & 0x0f0f0f0fu), q[6], sumi);
    sumi = dp4a_s32((int) ((w3 >> 4) & 0x0f0f0f0fu), q[7], sumi);
    sumi -= 8 * q8.sum_q;
    return (dw * dx) * (float) sumi;
}

__device__ __forceinline__ float dot_q8_0_q8_block(const uint8_t* __restrict__ blk, const BlockQ8_0S& q8) {
    const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    const float dw = __half2float(__ushort_as_half(d_bits));
    const float dx = __half2float(q8.d);
    const int* q = reinterpret_cast<const int*>(q8.qs);
    int sumi = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        sumi = dp4a_s32((int) load_u32_unaligned(blk + 2 + i * 4), q[i], sumi);
    }
    return (dw * dx) * (float) sumi;
}

// Batched RMSNorm: grid = B tokens, block = 256 threads.
__global__ void k_rmsnorm_batch(const float* __restrict__ X, const float* __restrict__ w,
                                float* __restrict__ Out, int n, float eps) {
    const int tok = (int) blockIdx.x;
    const float* x = X + (size_t) tok * (size_t) n;
    float* out = Out + (size_t) tok * (size_t) n;
    extern __shared__ float sh[];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = x[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        int nwarps = (blockDim.x + 31) >> 5;
        float v = threadIdx.x < nwarps ? sh[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) sh[0] = rsqrtf(v / (float) n + eps);
    }
    __syncthreads();
    float inv = sh[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * inv * w[i];
}

// Tiled multi-token F32 GEMM: loads each weight row ONCE across up to TN tokens (bit-identical to T=1!).
template <int TN>
__global__ void k_gemm_f32_tile(const float* __restrict__ W, const float* __restrict__ X,
                                float* __restrict__ Y, int M, int K, int B, bool relu2_out, bool add_to_y) {
    const int r = (int) blockIdx.x * 4 + ((int) threadIdx.x >> 5);
    const int lane = (int) threadIdx.x & 31;
    const int t0 = (int) blockIdx.y * TN;
    if (r >= M || t0 >= B) return;
    const int nt = min(TN, B - t0);
    const float* wr = W + (size_t) r * (size_t) K;
    float acc[TN];
    #pragma unroll
    for (int t = 0; t < TN; ++t) acc[t] = 0.0f;

    int i = lane * 4;
    for (; i + 3 < K; i += 128) {
        float4 wv = *reinterpret_cast<const float4*>(wr + i);
        #pragma unroll
        for (int t = 0; t < TN; ++t) {
            if (t < nt) {
                float4 xv = *reinterpret_cast<const float4*>(X + (size_t) (t0 + t) * (size_t) K + i);
                acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
    }
    for (int j = (K & ~3) + lane; j < K; j += 32) {
        float wv = wr[j];
        #pragma unroll
        for (int t = 0; t < TN; ++t) {
            if (t < nt) acc[t] += wv * X[(size_t) (t0 + t) * (size_t) K + j];
        }
    }
    #pragma unroll
    for (int t = 0; t < TN; ++t) {
        if (t < nt) {
            float s = warp_sum(acc[t]);
            if (lane == 0) {
                if (relu2_out) s = d_relu2(s);
                float* dst = Y + (size_t) (t0 + t) * (size_t) M + r;
                if (add_to_y) *dst += s;
                else *dst = s;
            }
        }
    }
}

// Tiled multi-token Q4_0 x Q8_0S __dp4a GEMM: loads each 18-byte Q4_0 block ONCE across up to TN tokens!
// Bit-for-bit identical per-token dot product to T=1 k_gemv_q4_0_q8.
template <int TN>
__global__ void k_gemm_q4_0_q8_tile(const uint8_t* __restrict__ W, size_t row_bytes,
                                    const BlockQ8_0S* __restrict__ Q8, float* __restrict__ Y,
                                    int M, int nb, int B, bool relu2_out, bool add_to_y) {
    const int r = (int) blockIdx.x * 4 + ((int) threadIdx.x >> 5);
    const int lane = (int) threadIdx.x & 31;
    const int t0 = (int) blockIdx.y * TN;
    if (r >= M || t0 >= B) return;
    const int nt = min(TN, B - t0);
    const uint8_t* wr = W + (size_t) r * row_bytes;
    float acc[TN];
    #pragma unroll
    for (int t = 0; t < TN; ++t) acc[t] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = wr + (size_t) b * 18;
        const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        const float dw = __half2float(__ushort_as_half(d_bits));
        const uint32_t w0 = load_u32_unaligned(blk + 2);
        const uint32_t w1 = load_u32_unaligned(blk + 6);
        const uint32_t w2 = load_u32_unaligned(blk + 10);
        const uint32_t w3 = load_u32_unaligned(blk + 14);
        const int u0 = (int) (w0 & 0x0f0f0f0fu);
        const int u1 = (int) (w1 & 0x0f0f0f0fu);
        const int u2 = (int) (w2 & 0x0f0f0f0fu);
        const int u3 = (int) (w3 & 0x0f0f0f0fu);
        const int u4 = (int) ((w0 >> 4) & 0x0f0f0f0fu);
        const int u5 = (int) ((w1 >> 4) & 0x0f0f0f0fu);
        const int u6 = (int) ((w2 >> 4) & 0x0f0f0f0fu);
        const int u7 = (int) ((w3 >> 4) & 0x0f0f0f0fu);
        #pragma unroll
        for (int t = 0; t < TN; ++t) {
            if (t < nt) {
                const BlockQ8_0S& q8 = Q8[(size_t) (t0 + t) * (size_t) nb + b];
                const int* q = reinterpret_cast<const int*>(q8.qs);
                int sumi = 0;
                sumi = dp4a_s32(u0, q[0], sumi);
                sumi = dp4a_s32(u1, q[1], sumi);
                sumi = dp4a_s32(u2, q[2], sumi);
                sumi = dp4a_s32(u3, q[3], sumi);
                sumi = dp4a_s32(u4, q[4], sumi);
                sumi = dp4a_s32(u5, q[5], sumi);
                sumi = dp4a_s32(u6, q[6], sumi);
                sumi = dp4a_s32(u7, q[7], sumi);
                sumi -= 8 * q8.sum_q;
                acc[t] += (dw * __half2float(q8.d)) * (float) sumi;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < TN; ++t) {
        if (t < nt) {
            float s = warp_sum(acc[t]);
            if (lane == 0) {
                if (relu2_out) s = d_relu2(s);
                float* dst = Y + (size_t) (t0 + t) * (size_t) M + r;
                if (add_to_y) *dst += s;
                else *dst = s;
            }
        }
    }
}

template <int TN>
__global__ void k_gemm_q8_0_q8_tile(const uint8_t* __restrict__ W, size_t row_bytes,
                                    const BlockQ8_0S* __restrict__ Q8, float* __restrict__ Y,
                                    int M, int nb, int B, bool relu2_out, bool add_to_y) {
    const int r = (int) blockIdx.x * 4 + ((int) threadIdx.x >> 5);
    const int lane = (int) threadIdx.x & 31;
    const int t0 = (int) blockIdx.y * TN;
    if (r >= M || t0 >= B) return;
    const int nt = min(TN, B - t0);
    const uint8_t* wr = W + (size_t) r * row_bytes;
    float acc[TN];
    #pragma unroll
    for (int t = 0; t < TN; ++t) acc[t] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = wr + (size_t) b * 34;
        const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        const float dw = __half2float(__ushort_as_half(d_bits));
        int wv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) wv[i] = (int) load_u32_unaligned(blk + 2 + i * 4);
        #pragma unroll
        for (int t = 0; t < TN; ++t) {
            if (t < nt) {
                const BlockQ8_0S& q8 = Q8[(size_t) (t0 + t) * (size_t) nb + b];
                const int* q = reinterpret_cast<const int*>(q8.qs);
                int sumi = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) sumi = dp4a_s32(wv[i], q[i], sumi);
                acc[t] += (dw * __half2float(q8.d)) * (float) sumi;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < TN; ++t) {
        if (t < nt) {
            float s = warp_sum(acc[t]);
            if (lane == 0) {
                if (relu2_out) s = d_relu2(s);
                float* dst = Y + (size_t) (t0 + t) * (size_t) M + r;
                if (add_to_y) *dst += s;
                else *dst = s;
            }
        }
    }
}

// Device-side batched Top-K MoE router: grid = B tokens, 128 threads/CTA, zero D2H sync!
__global__ void k_moe_topk_router_batch(const float* __restrict__ router_logits,
                                        const float* __restrict__ exp_bias,
                                        int32_t* __restrict__ topk_ids,
                                        float* __restrict__ topk_w,
                                        int n_expert, int K, bool norm, float scale) {
    const int tok = (int) blockIdx.x;
    const float* rl = router_logits + (size_t) tok * (size_t) n_expert;
    int32_t* out_ids = topk_ids + (size_t) tok * (size_t) K;
    float* out_w = topk_w + (size_t) tok * (size_t) K;
    __shared__ float sh_s[256];
    __shared__ float sh_c[256];
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        float s = 1.0f / (1.0f + expf(-rl[e]));
        sh_s[e] = s;
        sh_c[e] = s + (exp_bias ? exp_bias[e] : 0.0f);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum_w = 0.0f;
        for (int k = 0; k < K; ++k) {
            int best_e = -1;
            float best_c = -1e38f;
            for (int e = 0; e < n_expert; ++e) {
                float c = sh_c[e];
                if (best_e < 0 || c > best_c) {
                    best_c = c;
                    best_e = e;
                }
            }
            out_ids[k] = best_e;
            out_w[k] = sh_s[best_e];
            sum_w += sh_s[best_e];
            sh_c[best_e] = -1e38f;
        }
        const float denom = norm ? (sum_w + 1e-20f) : 1.0f;
        for (int k = 0; k < K; ++k) out_w[k] = (out_w[k] / denom) * scale;
    }
}

// Batched Top-K MoE Up + fused ReLU^2: grid = ((eff+3)/4, K, B)
__global__ void k_moe_up_relu2_q4_0_batch(const uint8_t* __restrict__ W_base, size_t slice_bytes, size_t row_bytes,
                                          const int32_t* __restrict__ topk_ids,
                                          const BlockQ8_0S* __restrict__ Q8_x,
                                          float* __restrict__ out_up, int eff, int nb, int K) {
    const int tok = (int) blockIdx.z;
    const int k = (int) blockIdx.y;
    const int r = (int) blockIdx.x * 4 + ((int) threadIdx.x >> 5);
    const int lane = (int) threadIdx.x & 31;
    if (r >= eff) return;
    const int e = topk_ids[(size_t) tok * (size_t) K + k];
    const uint8_t* wr = W_base + (size_t) e * slice_bytes + (size_t) r * row_bytes;
    const BlockQ8_0S* q8 = Q8_x + (size_t) tok * (size_t) nb;
    float s = 0.0f;
    for (int b = lane; b < nb; b += 32) s += dot_q4_0_q8_block(wr + (size_t) b * 18, q8[b]);
    s = warp_sum(s);
    if (lane == 0) out_up[((size_t) tok * (size_t) K + (size_t) k) * (size_t) eff + (size_t) r] = d_relu2(s);
}

__global__ void k_moe_up_relu2_q8_0_batch(const uint8_t* __restrict__ W_base, size_t slice_bytes, size_t row_bytes,
                                          const int32_t* __restrict__ topk_ids,
                                          const BlockQ8_0S* __restrict__ Q8_x,
                                          float* __restrict__ out_up, int eff, int nb, int K) {
    const int tok = (int) blockIdx.z;
    const int k = (int) blockIdx.y;
    const int r = (int) blockIdx.x * 4 + ((int) threadIdx.x >> 5);
    const int lane = (int) threadIdx.x & 31;
    if (r >= eff) return;
    const int e = topk_ids[(size_t) tok * (size_t) K + k];
    const uint8_t* wr = W_base + (size_t) e * slice_bytes + (size_t) r * row_bytes;
    const BlockQ8_0S* q8 = Q8_x + (size_t) tok * (size_t) nb;
    float s = 0.0f;
    for (int b = lane; b < nb; b += 32) s += dot_q8_0_q8_block(wr + (size_t) b * 34, q8[b]);
    s = warp_sum(s);
    if (lane == 0) out_up[((size_t) tok * (size_t) K + (size_t) k) * (size_t) eff + (size_t) r] = d_relu2(s);
}

__global__ void k_moe_up_relu2_f32_batch(const float* __restrict__ W_base, size_t slice_floats,
                                         const int32_t* __restrict__ topk_ids,
                                         const float* __restrict__ X,
                                         float* __restrict__ out_up, int eff, int K_in, int K) {
    const int tok = (int) blockIdx.z;
    const int k = (int) blockIdx.y;
    const int r = (int) blockIdx.x * 4 + ((int) threadIdx.x >> 5);
    const int lane = (int) threadIdx.x & 31;
    if (r >= eff) return;
    const int e = topk_ids[(size_t) tok * (size_t) K + k];
    const float* wr = W_base + (size_t) e * slice_floats + (size_t) r * (size_t) K_in;
    const float* x = X + (size_t) tok * (size_t) K_in;
    float s = 0.0f;
    for (int i = lane; i < K_in; i += 32) s += wr[i] * x[i];
    s = warp_sum(s);
    if (lane == 0) out_up[((size_t) tok * (size_t) K + (size_t) k) * (size_t) eff + (size_t) r] = d_relu2(s);
}

// Batched Fused Top-K MoE Down + weighted residual add directly into d_X: grid = ((D+3)/4, B)
__global__ void k_moe_down_accum_q4_0_batch(const uint8_t* __restrict__ W_base, size_t slice_bytes, size_t row_bytes,
                                            const int32_t* __restrict__ topk_ids,
                                            const float* __restrict__ topk_w,
                                            const BlockQ8_0S* __restrict__ Q8_up,
                                            float* __restrict__ d_X, int D, int nb_eff, int K) {
    const int tok = (int) blockIdx.y;
    const int r = (int) blockIdx.x * 4 + ((int) threadIdx.x >> 5);
    const int lane = (int) threadIdx.x & 31;
    if (r >= D) return;
    const int32_t* ids = topk_ids + (size_t) tok * (size_t) K;
    const float* ws = topk_w + (size_t) tok * (size_t) K;
    const BlockQ8_0S* qtok = Q8_up + (size_t) tok * (size_t) K * (size_t) nb_eff;
    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int e = ids[k];
        const uint8_t* wr = W_base + (size_t) e * slice_bytes + (size_t) r * row_bytes;
        const BlockQ8_0S* qk = qtok + (size_t) k * (size_t) nb_eff;
        float s = 0.0f;
        for (int b = lane; b < nb_eff; b += 32) s += dot_q4_0_q8_block(wr + (size_t) b * 18, qk[b]);
        s = warp_sum(s);
        if (lane == 0) total += ws[k] * s;
    }
    if (lane == 0) d_X[(size_t) tok * (size_t) D + r] += total;
}

__global__ void k_moe_down_accum_q8_0_batch(const uint8_t* __restrict__ W_base, size_t slice_bytes, size_t row_bytes,
                                            const int32_t* __restrict__ topk_ids,
                                            const float* __restrict__ topk_w,
                                            const BlockQ8_0S* __restrict__ Q8_up,
                                            float* __restrict__ d_X, int D, int nb_eff, int K) {
    const int tok = (int) blockIdx.y;
    const int r = (int) blockIdx.x * 4 + ((int) threadIdx.x >> 5);
    const int lane = (int) threadIdx.x & 31;
    if (r >= D) return;
    const int32_t* ids = topk_ids + (size_t) tok * (size_t) K;
    const float* ws = topk_w + (size_t) tok * (size_t) K;
    const BlockQ8_0S* qtok = Q8_up + (size_t) tok * (size_t) K * (size_t) nb_eff;
    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int e = ids[k];
        const uint8_t* wr = W_base + (size_t) e * slice_bytes + (size_t) r * row_bytes;
        const BlockQ8_0S* qk = qtok + (size_t) k * (size_t) nb_eff;
        float s = 0.0f;
        for (int b = lane; b < nb_eff; b += 32) s += dot_q8_0_q8_block(wr + (size_t) b * 34, qk[b]);
        s = warp_sum(s);
        if (lane == 0) total += ws[k] * s;
    }
    if (lane == 0) d_X[(size_t) tok * (size_t) D + r] += total;
}

__global__ void k_moe_down_accum_f32_batch(const float* __restrict__ W_base, size_t slice_floats,
                                           const int32_t* __restrict__ topk_ids,
                                           const float* __restrict__ topk_w,
                                           const float* __restrict__ up_act,
                                           float* __restrict__ d_X, int D, int eff, int K) {
    const int tok = (int) blockIdx.y;
    const int r = (int) blockIdx.x * 4 + ((int) threadIdx.x >> 5);
    const int lane = (int) threadIdx.x & 31;
    if (r >= D) return;
    const int32_t* ids = topk_ids + (size_t) tok * (size_t) K;
    const float* ws = topk_w + (size_t) tok * (size_t) K;
    const float* utok = up_act + (size_t) tok * (size_t) K * (size_t) eff;
    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int e = ids[k];
        const float* wr = W_base + (size_t) e * slice_floats + (size_t) r * (size_t) eff;
        const float* uk = utok + (size_t) k * (size_t) eff;
        float s = 0.0f;
        for (int i = lane; i < eff; i += 32) s += wr[i] * uk[i];
        s = warp_sum(s);
        if (lane == 0) total += ws[k] * s;
    }
    if (lane == 0) d_X[(size_t) tok * (size_t) D + r] += total;
}

// Batched causal depthwise conv1d + SiLU: loads conv_state ONCE into registers across all B tokens!
__global__ void k_mamba_conv_silu_batch(const float* __restrict__ mproj, int ssm_in_dim, int ssm_inner_size,
                                        float* __restrict__ conv_state, const float* __restrict__ conv_w,
                                        const float* __restrict__ conv_b, float* __restrict__ out,
                                        int conv_dim, int conv_k, int B) {
    const int c = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (c >= conv_dim) return;
    const int hist = conv_k - 1;
    float* st = conv_state + (size_t) c * hist;
    const float* w = conv_w + (size_t) c * conv_k;
    const float bias = conv_b ? conv_b[c] : 0.0f;
    // Fast register path for conv_k == 4 (standard Mamba-2)
    if (conv_k == 4) {
        float s0 = st[0], s1 = st[1], s2 = st[2];
        const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
        for (int t = 0; t < B; ++t) {
            const float cur = mproj[(size_t) t * (size_t) ssm_in_dim + (size_t) ssm_inner_size + (size_t) c];
            const float acc = bias + s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
            s0 = s1; s1 = s2; s2 = cur;
            out[(size_t) t * (size_t) conv_dim + (size_t) c] = d_silu(acc);
        }
        st[0] = s0; st[1] = s1; st[2] = s2;
        return;
    }
    for (int t = 0; t < B; ++t) {
        float acc = bias;
        for (int k = 0; k < hist; ++k) acc += st[k] * w[k];
        const float cur = mproj[(size_t) t * (size_t) ssm_in_dim + (size_t) ssm_inner_size + (size_t) c];
        acc += cur * w[conv_k - 1];
        for (int k = 0; k + 1 < hist; ++k) st[k] = st[k + 1];
        if (hist > 0) st[hist - 1] = cur;
        out[(size_t) t * (size_t) conv_dim + (size_t) c] = d_silu(acc);
    }
}

// Single-load coalesced batched Mamba-2 SSM recurrence:
// Outer loop over n=0..d_state-1 loads S[h, n, d] ONCE into a register, advances across all B tokens,
// and writes S[h, n, d] back ONCE! B-fold reduction in SSM state DRAM traffic, bit-identical FP32 math!
__global__ void k_mamba_ssm_batch_coalesced(const float* __restrict__ mconv, int conv_dim,
                                            const float* __restrict__ mproj, int ssm_in_dim, int ssm_inner_size,
                                            const float* __restrict__ dt_bias, const float* __restrict__ A_vec,
                                            const float* __restrict__ D_vec, float* __restrict__ ssm_state,
                                            float* __restrict__ y_out,
                                            int n_heads, int head_dim, int d_state, int n_groups, int B) {
    const int h = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    if (h >= n_heads || d >= head_dim) return;
    const int g = h / (n_heads / n_groups);
    const float dt_b = dt_bias[h];
    const float A_h = A_vec[h];
    const float D_h = D_vec[h];
    const int dt_off = ssm_inner_size + conv_dim + h;
    const int b_base = ssm_inner_size + g * d_state;
    const int c_base = ssm_inner_size + n_groups * d_state + g * d_state;

    float dA_reg[kMaxCudaBatch];
    float dtx_reg[kMaxCudaBatch];
    float y_reg[kMaxCudaBatch];
    for (int t = 0; t < B; ++t) {
        const float dt = d_softplus(mproj[(size_t) t * (size_t) ssm_in_dim + dt_off] + dt_b);
        const float xval = mconv[(size_t) t * (size_t) conv_dim + h * head_dim + d];
        dA_reg[t] = expf(dt * A_h);
        dtx_reg[t] = dt * xval;
        y_reg[t] = D_h * xval;
    }

    float* S_base = ssm_state + (size_t) h * (size_t) d_state * (size_t) head_dim + (size_t) d;
    for (int n = 0; n < d_state; ++n) {
        float* sp = S_base + (size_t) n * (size_t) head_dim;
        float s = *sp;
        for (int t = 0; t < B; ++t) {
            const float* mc = mconv + (size_t) t * (size_t) conv_dim;
            s = s * dA_reg[t] + dtx_reg[t] * mc[b_base + n];
            y_reg[t] += s * mc[c_base + n];
        }
        *sp = s;
    }

    for (int t = 0; t < B; ++t) {
        y_out[(size_t) t * (size_t) ssm_inner_size + h * head_dim + d] = y_reg[t];
    }
}

__global__ void k_mamba_gated_rmsnorm_batch(float* __restrict__ Y, int ssm_inner_size,
                                            const float* __restrict__ mproj, int ssm_in_dim,
                                            const float* __restrict__ w, int n_groups, int group_size, float eps) {
    const int g = (int) blockIdx.x;
    const int tok = (int) blockIdx.y;
    if (g >= n_groups) return;
    float* yg = Y + (size_t) tok * (size_t) ssm_inner_size + g * group_size;
    const float* zg = mproj + (size_t) tok * (size_t) ssm_in_dim + g * group_size;
    const float* wg = w + g * group_size;
    __shared__ float sh[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float v = yg[i] * d_silu(zg[i]);
        yg[i] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        int nw = (blockDim.x + 31) >> 5;
        float v = threadIdx.x < nw ? sh[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) sh[0] = rsqrtf(v / (float) group_size + eps);
    }
    __syncthreads();
    float inv = sh[0];
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) yg[i] = yg[i] * inv * wg[i];
}

// Batched causal register-resident NoPE GQA attention: grid = (Hq, B), block = 128 threads.
__global__ void k_nope_attn_batch_reg(const float* __restrict__ Q, const float* __restrict__ k_cache,
                                      const float* __restrict__ v_cache, float* __restrict__ ctx_out,
                                      int pos0, int Hq, int Hkv, int hd) {
    const int h = (int) blockIdx.x;
    const int tok = (int) blockIdx.y;
    if (h >= Hq) return;
    const int pos = pos0 + tok;
    const int kv_stride = Hkv * hd;
    const int hkv = h / (Hq / Hkv);
    const float* qh = Q + ((size_t) tok * (size_t) Hq + (size_t) h) * (size_t) hd;
    float* oh = ctx_out + ((size_t) tok * (size_t) Hq + (size_t) h) * (size_t) hd;
    const float scale = rsqrtf((float) hd);
    const int tid = (int) threadIdx.x;

    if (hd <= (int) blockDim.x) {
        const float q_reg = (tid < hd) ? qh[tid] : 0.0f;
        float o_reg = 0.0f;
        float m = -1e30f;
        float l = 0.0f;
        __shared__ float s_dot[32];
        for (int t = 0; t <= pos; ++t) {
            const float* kh = k_cache + (size_t) t * kv_stride + hkv * hd;
            const float* vh = v_cache + (size_t) t * kv_stride + hkv * hd;
            float dot = (tid < hd) ? (q_reg * kh[tid]) : 0.0f;
            dot = warp_sum(dot);
            if ((tid & 31) == 0) s_dot[tid >> 5] = dot;
            __syncthreads();
            if (tid < 32) {
                int nw = (blockDim.x + 31) >> 5;
                float v = tid < nw ? s_dot[tid] : 0.0f;
                v = warp_sum(v);
                if (tid == 0) s_dot[0] = v * scale;
            }
            __syncthreads();
            const float sc = s_dot[0];
            __syncthreads();
            const float m_new = fmaxf(m, sc);
            const float alpha = (t == 0) ? 0.0f : expf(m - m_new);
            const float p = expf(sc - m_new);
            l = l * alpha + p;
            if (tid < hd) o_reg = o_reg * alpha + p * vh[tid];
            m = m_new;
        }
        const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
        if (tid < hd) oh[tid] = o_reg * inv_l;
        return;
    }

    for (int d = tid; d < hd; d += blockDim.x) oh[d] = 0.0f;
    float m = -1e30f;
    float l = 0.0f;
    __shared__ float s_dot[32];
    for (int t = 0; t <= pos; ++t) {
        const float* kh = k_cache + (size_t) t * kv_stride + hkv * hd;
        const float* vh = v_cache + (size_t) t * kv_stride + hkv * hd;
        float dot = 0.0f;
        for (int d = tid; d < hd; d += blockDim.x) dot += qh[d] * kh[d];
        dot = warp_sum(dot);
        if ((tid & 31) == 0) s_dot[tid >> 5] = dot;
        __syncthreads();
        if (tid < 32) {
            int nw = (blockDim.x + 31) >> 5;
            float v = tid < nw ? s_dot[tid] : 0.0f;
            v = warp_sum(v);
            if (tid == 0) s_dot[0] = v * scale;
        }
        __syncthreads();
        const float sc = s_dot[0];
        __syncthreads();
        const float m_new = fmaxf(m, sc);
        const float alpha = (t == 0) ? 0.0f : expf(m - m_new);
        const float p = expf(sc - m_new);
        l = l * alpha + p;
        for (int d = tid; d < hd; d += blockDim.x) oh[d] = oh[d] * alpha + p * vh[d];
        m = m_new;
    }
    const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
    for (int d = tid; d < hd; d += blockDim.x) oh[d] *= inv_l;
}

// Two-stage deterministic GPU argmax (tie-break: smallest index wins, matching Nemotron3Engine::sample_next).
// Returns -1 if any logit is non-finite (NaN / Inf).
__global__ void k_argmax_stage1(const float* __restrict__ x, int n, float* __restrict__ out_val, int32_t* __restrict__ out_idx) {
    __shared__ float sh_v[32];
    __shared__ int32_t sh_i[32];
    float best_v = -INFINITY;
    int32_t best_i = n;
    int bad = 0;
    const int stride = (int) blockDim.x * (int) gridDim.x;
    for (int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x; i < n; i += stride) {
        float v = x[i];
        if (!isfinite(v)) {
            bad = 1;
        } else if (best_i == n || v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    if (bad) best_i = -1;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (best_i < 0 || oi < 0) {
            best_i = -1;
        } else if (oi < n && (best_i == n || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((threadIdx.x & 31) == 0) {
        sh_v[threadIdx.x >> 5] = best_v;
        sh_i[threadIdx.x >> 5] = best_i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int nw = (int) (blockDim.x + 31) >> 5;
        float bv = sh_v[0];
        int32_t bi = sh_i[0];
        for (int w = 1; w < nw; ++w) {
            if (bi < 0 || sh_i[w] < 0) {
                bi = -1;
            } else if (sh_i[w] < n && (bi == n || sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi))) {
                bv = sh_v[w];
                bi = sh_i[w];
            }
        }
        out_val[blockIdx.x] = bv;
        out_idx[blockIdx.x] = bi;
    }
}

__global__ void k_argmax_stage2(const float* __restrict__ in_val, const int32_t* __restrict__ in_idx, int n, int32_t* __restrict__ out_tok) {
    if (threadIdx.x == 0) {
        float bv = in_val[0];
        int32_t bi = in_idx[0];
        for (int i = 1; i < n; ++i) {
            if (bi < 0 || in_idx[i] < 0) {
                bi = -1;
            } else if (in_val[i] > bv || (in_val[i] == bv && in_idx[i] < bi)) {
                bv = in_val[i];
                bi = in_idx[i];
            }
        }
        *out_tok = bi;
    }
}

// ---- Legacy bit-exact FP32-dequant kernels (default --cuda path, identical to ca73202c8) ----
__device__ __forceinline__ float warp_sum_legacy(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__global__ void k_rmsnorm_legacy(const float* x, const float* w, float* out, int n, float eps) {
    extern __shared__ float sh[];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = x[i];
        ss += v * v;
    }
    ss = warp_sum_legacy(ss);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        int nwarps = (blockDim.x + 31) >> 5;
        float v = threadIdx.x < nwarps ? sh[threadIdx.x] : 0.0f;
        v = warp_sum_legacy(v);
        if (threadIdx.x == 0) sh[0] = rsqrtf(v / (float) n + eps);
    }
    __syncthreads();
    float inv = sh[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * inv * w[i];
}

__global__ void k_matvec_f32_legacy(const float* W, const float* x, float* y, int M, int K) {
    int r = blockIdx.x;
    if (r >= M) return;
    const float* wr = W + (size_t) r * (size_t) K;
    float s = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) s += wr[i] * x[i];
    s = warp_sum_legacy(s);
    __shared__ float sh[32];
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        int nw = (blockDim.x + 31) >> 5;
        float v = threadIdx.x < nw ? sh[threadIdx.x] : 0.0f;
        v = warp_sum_legacy(v);
        if (threadIdx.x == 0) y[r] = v;
    }
}

__global__ void k_matvec_q4_0_legacy(const uint8_t* W, size_t row_bytes, const float* x, float* y, int M, int K) {
    int r = blockIdx.x;
    if (r >= M) return;
    const uint8_t* wr = W + (size_t) r * row_bytes;
    int nb = K >> 5;
    float s = 0.0f;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        const uint8_t* blk = wr + (size_t) b * 18;
        uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        float d = __half2float(__ushort_as_half(d_bits));
        const float* xb = x + b * 32;
        float bs = 0.0f;
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = blk[2 + j];
            int q0 = (int) (byte & 0x0f) - 8;
            int q1 = (int) (byte >> 4) - 8;
            bs += (float) q0 * xb[j] + (float) q1 * xb[j + 16];
        }
        s += d * bs;
    }
    s = warp_sum_legacy(s);
    __shared__ float sh[32];
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        int nw = (blockDim.x + 31) >> 5;
        float v = threadIdx.x < nw ? sh[threadIdx.x] : 0.0f;
        v = warp_sum_legacy(v);
        if (threadIdx.x == 0) y[r] = v;
    }
}

__global__ void k_matvec_q8_0_legacy(const uint8_t* W, size_t row_bytes, const float* x, float* y, int M, int K) {
    int r = blockIdx.x;
    if (r >= M) return;
    const uint8_t* wr = W + (size_t) r * row_bytes;
    int nb = K >> 5;
    float s = 0.0f;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        const uint8_t* blk = wr + (size_t) b * 34;
        uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        float d = __half2float(__ushort_as_half(d_bits));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        const float* xb = x + b * 32;
        float bs = 0.0f;
        for (int j = 0; j < 32; ++j) bs += (float) qs[j] * xb[j];
        s += d * bs;
    }
    s = warp_sum_legacy(s);
    __shared__ float sh[32];
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        int nw = (blockDim.x + 31) >> 5;
        float v = threadIdx.x < nw ? sh[threadIdx.x] : 0.0f;
        v = warp_sum_legacy(v);
        if (threadIdx.x == 0) y[r] = v;
    }
}

__global__ void k_mamba_conv_silu_legacy(const float* xBC_in, float* conv_state, const float* conv_w,
                                         const float* conv_b, float* out, int conv_dim, int conv_k) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    int hist = conv_k - 1;
    float* st = conv_state + (size_t) c * hist;
    const float* w = conv_w + (size_t) c * conv_k;
    float acc = conv_b ? conv_b[c] : 0.0f;
    for (int k = 0; k < hist; ++k) acc += st[k] * w[k];
    float cur = xBC_in[c];
    acc += cur * w[conv_k - 1];
    for (int k = 0; k + 1 < hist; ++k) st[k] = st[k + 1];
    if (hist > 0) st[hist - 1] = cur;
    out[c] = d_silu(acc);
}

__global__ void k_mamba_ssm_step_legacy(const float* x_act, const float* B_act, const float* C_act,
                                        const float* dt_in, const float* dt_bias, const float* A_vec,
                                        const float* D_vec, float* ssm_state, float* y_out,
                                        int n_heads, int head_dim, int d_state, int n_groups) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (h >= n_heads || d >= head_dim) return;
    int heads_per_group = n_heads / n_groups;
    int g = h / heads_per_group;
    float dt = d_softplus(dt_in[h] + dt_bias[h]);
    float dA = expf(dt * A_vec[h]);
    float Dh = D_vec[h];
    float xval = x_act[h * head_dim + d];
    float dt_x = dt * xval;
    const float* Bg = B_act + g * d_state;
    const float* Cg = C_act + g * d_state;
    float* Srow = ssm_state + ((size_t) h * head_dim + d) * d_state;
    float yacc = 0.0f;
    for (int n = 0; n < d_state; ++n) {
        float s = Srow[n] * dA + dt_x * Bg[n];
        Srow[n] = s;
        yacc += s * Cg[n];
    }
    y_out[h * head_dim + d] = yacc + Dh * xval;
}

__global__ void k_mamba_gated_rmsnorm_legacy(float* y, const float* z, const float* w,
                                             int n_groups, int group_size, float eps) {
    int g = blockIdx.x;
    if (g >= n_groups) return;
    float* yg = y + g * group_size;
    const float* zg = z + g * group_size;
    const float* wg = w + g * group_size;
    __shared__ float sh[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float v = yg[i] * d_silu(zg[i]);
        yg[i] = v;
        ss += v * v;
    }
    ss = warp_sum_legacy(ss);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        int nw = (blockDim.x + 31) >> 5;
        float v = threadIdx.x < nw ? sh[threadIdx.x] : 0.0f;
        v = warp_sum_legacy(v);
        if (threadIdx.x == 0) sh[0] = rsqrtf(v / (float) group_size + eps);
    }
    __syncthreads();
    float inv = sh[0];
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) yg[i] = yg[i] * inv * wg[i];
}

__global__ void k_relu2_legacy(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = d_relu2(x[i]);
}

__global__ void k_add_scaled_legacy(float* dst, const float* src, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += scale * src[i];
}

__global__ void k_nope_attn_step_legacy(const float* q, const float* k_cache, const float* v_cache,
                                        float* ctx_out, int pos, int Hq, int Hkv, int hd) {
    int h = blockIdx.x;
    if (h >= Hq) return;
    int kv_stride = Hkv * hd;
    int hkv = h / (Hq / Hkv);
    const float* qh = q + h * hd;
    float* oh = ctx_out + h * hd;
    float scale = rsqrtf((float) hd);
    for (int d = threadIdx.x; d < hd; d += blockDim.x) oh[d] = 0.0f;
    float m = -1e30f;
    float l = 0.0f;
    __shared__ float s_dot[32];
    for (int t = 0; t <= pos; ++t) {
        const float* kh = k_cache + (size_t) t * kv_stride + hkv * hd;
        const float* vh = v_cache + (size_t) t * kv_stride + hkv * hd;
        float dot = 0.0f;
        for (int d = threadIdx.x; d < hd; d += blockDim.x) dot += qh[d] * kh[d];
        dot = warp_sum_legacy(dot);
        if ((threadIdx.x & 31) == 0) s_dot[threadIdx.x >> 5] = dot;
        __syncthreads();
        if (threadIdx.x < 32) {
            int nw = (blockDim.x + 31) >> 5;
            float v = threadIdx.x < nw ? s_dot[threadIdx.x] : 0.0f;
            v = warp_sum_legacy(v);
            if (threadIdx.x == 0) s_dot[0] = v * scale;
        }
        __syncthreads();
        float sc = s_dot[0];
        __syncthreads();
        float m_new = fmaxf(m, sc);
        float alpha = (t == 0) ? 0.0f : expf(m - m_new);
        float p = expf(sc - m_new);
        l = l * alpha + p;
        for (int d = threadIdx.x; d < hd; d += blockDim.x) oh[d] = oh[d] * alpha + p * vh[d];
        m = m_new;
    }
    float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) oh[d] *= inv_l;
}

bool launch_matvec_legacy(const DevTensor& w, const float* d_x, float* d_y, int64_t slice, std::string& err) {
    const uint8_t* base = static_cast<const uint8_t*>(w.ptr) + (size_t) slice * w.slice_bytes;
    const int M = (int) w.ne1;
    const int K = (int) w.ne0;
    if (w.type == strata::quant::Type::F32) {
        k_matvec_f32_legacy<<<M, 256>>>(reinterpret_cast<const float*>(base), d_x, d_y, M, K);
    } else if (w.type == strata::quant::Type::Q4_0) {
        k_matvec_q4_0_legacy<<<M, 128>>>(base, w.row_bytes, d_x, d_y, M, K);
    } else if (w.type == strata::quant::Type::Q8_0) {
        k_matvec_q8_0_legacy<<<M, 128>>>(base, w.row_bytes, d_x, d_y, M, K);
    } else {
        err = "nemotron3 cuda: unsupported weight quant type for GPU matvec";
        return false;
    }
    N3_CUDA_CHECK(cudaGetLastError());
    return true;
}

bool upload_tensor(const TensorView& tv, DevTensor& dt, std::vector<void*>& allocs, std::string& err) {
    if (!tv.valid()) return true;
    size_t bytes = (size_t) tv.ne2 * tv.slice_bytes;
    void* p = nullptr;
    N3_CUDA_CHECK(cudaMalloc(&p, bytes));
    allocs.push_back(p);
    N3_CUDA_CHECK(cudaMemcpy(p, tv.data, bytes, cudaMemcpyHostToDevice));
    dt.ptr = p;
    dt.type = tv.type;
    dt.ne0 = tv.ne0;
    dt.ne1 = tv.ne1;
    dt.ne2 = tv.ne2;
    dt.row_bytes = tv.row_bytes;
    dt.slice_bytes = tv.slice_bytes;
    return true;
}

bool launch_gemm_batch(const DevTensor& w, const float* d_X, const BlockQ8_0S* d_Q8,
                       float* d_Y, int B, bool relu2_out, bool add_to_y, std::string& err) {
    const uint8_t* base = static_cast<const uint8_t*>(w.ptr);
    const int M = (int) w.ne1;
    const int K = (int) w.ne0;
    const int row_blocks = (M + 3) / 4;
    auto dispatch = [&](auto tag) {
        constexpr int TN = decltype(tag)::value;
        const dim3 grid(row_blocks, (B + TN - 1) / TN);
        if (w.type == strata::quant::Type::F32) {
            k_gemm_f32_tile<TN><<<grid, 128>>>(reinterpret_cast<const float*>(base), d_X, d_Y, M, K, B, relu2_out, add_to_y);
        } else if (w.type == strata::quant::Type::Q4_0) {
            k_gemm_q4_0_q8_tile<TN><<<grid, 128>>>(base, w.row_bytes, d_Q8, d_Y, M, K >> 5, B, relu2_out, add_to_y);
        } else if (w.type == strata::quant::Type::Q8_0) {
            k_gemm_q8_0_q8_tile<TN><<<grid, 128>>>(base, w.row_bytes, d_Q8, d_Y, M, K >> 5, B, relu2_out, add_to_y);
        }
    };
    if (w.type != strata::quant::Type::F32 && w.type != strata::quant::Type::Q4_0 && w.type != strata::quant::Type::Q8_0) {
        err = "nemotron3 cuda: unsupported weight quant type for GPU gemm";
        return false;
    }
    if (B == 1) dispatch(std::integral_constant<int, 1>{});
    else if (B <= 2) dispatch(std::integral_constant<int, 2>{});
    else if (B <= 4) dispatch(std::integral_constant<int, 4>{});
    else dispatch(std::integral_constant<int, 8>{});
    N3_CUDA_CHECK(cudaGetLastError());
    return true;
}

}  // namespace

struct DevLayer {
    LayerKind kind;
    DevTensor attn_norm;
    DevTensor ssm_in, ssm_conv1d_w, ssm_conv1d_b, ssm_dt_bias, ssm_a, ssm_d, ssm_norm, ssm_out;
    DevTensor ffn_gate_inp, exp_probs_b, ffn_up_exps, ffn_down_exps, ffn_up_shexp, ffn_down_shexp;
    DevTensor attn_q, attn_k, attn_v, attn_output;
};

struct CudaContext {
    const Nemotron3Model* model = nullptr;
    int64_t max_ctx = 0;
    int64_t layer_begin = 0;
    int64_t layer_end = 0;
    bool load_head = true;
    bool fast = false;
    int64_t local_mamba = 0;
    int64_t local_attn = 0;
    std::vector<int32_t> local_mamba_slot;
    std::vector<int32_t> local_attn_slot;
    std::vector<void*> allocs;
    std::vector<void*> host_pinned;
    DevTensor output_norm, output;
    std::vector<DevLayer> layers;

    float* d_conv_state = nullptr;
    float* d_ssm_state = nullptr;
    float* d_k_cache = nullptr;
    float* d_v_cache = nullptr;
    size_t conv_bytes = 0, ssm_bytes = 0;

    // Batched device scratch (capacity = kMaxCudaBatch tokens) + legacy single-token scratch
    float *d_x = nullptr, *d_xn = nullptr, *d_mproj = nullptr, *d_mconv = nullptr, *d_my = nullptr;
    float *d_tmp = nullptr, *d_moe_down = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_router = nullptr, *d_moe_up = nullptr, *d_sh_up = nullptr;
    int32_t* d_topk_ids = nullptr;
    float* d_topk_w = nullptr;
    BlockQ8_0S* d_q8_act = nullptr;
    BlockQ8_0S* d_q8_moe = nullptr;
    float *d_q = nullptr, *d_ctx = nullptr, *d_logits = nullptr;
    float* d_am_val = nullptr;
    int32_t* d_am_idx = nullptr;
    int32_t* d_am_tok = nullptr;

    float* h_pin_x = nullptr;
    float* h_pin_logits = nullptr;
    int32_t* h_pin_tok = nullptr;
};

CudaContext* cuda_create(const Nemotron3Model* model, int64_t max_ctx, int device,
                         int64_t layer_begin, int64_t layer_end, bool load_head, bool fast, std::string& err) {
    if (cudaSetDevice(device) != cudaSuccess) {
        err = "nemotron3 cuda: cudaSetDevice failed";
        return nullptr;
    }
    const auto& cfg = model->config();
    if (layer_end < 0) layer_end = cfg.n_layers;
    if (layer_begin < 0 || layer_end > cfg.n_layers || layer_begin >= layer_end) {
        err = "nemotron3 cuda: invalid layer range";
        return nullptr;
    }
    if (cfg.use_rope || cfg.n_mlp > 0 || cfg.n_expert_group > 1 || (fast && cfg.n_expert > 256) ||
        (load_head && model->output_norm().type != strata::quant::Type::F32)) {
        err = "nemotron3 cuda: unsupported layer kind, RoPE, group routing, n_expert>256, or non-F32 output_norm";
        return nullptr;
    }
    for (int64_t l = layer_begin; l < layer_end; ++l) {
        if (model->layers()[(size_t) l].attn_norm.type != strata::quant::Type::F32) {
            err = "nemotron3 cuda: expected F32 attn_norm";
            return nullptr;
        }
    }
    auto* ctx = new CudaContext();
    ctx->model = model;
    ctx->max_ctx = max_ctx;
    ctx->layer_begin = layer_begin;
    ctx->layer_end = layer_end;
    ctx->load_head = load_head;
    ctx->fast = fast;
    ctx->local_mamba_slot.assign((size_t) cfg.n_layers, -1);
    ctx->local_attn_slot.assign((size_t) cfg.n_layers, -1);

    auto alloc_bytes = [&](void*& ptr, size_t bytes) -> bool {
        void* p = nullptr;
        if (cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
            err = "nemotron3 cuda: OOM allocating device buffer";
            return false;
        }
        ctx->allocs.push_back(p);
        ptr = p;
        return true;
    };
    auto alloc_f32 = [&](float*& ptr, size_t n) -> bool {
        void* p = nullptr;
        if (!alloc_bytes(p, n * sizeof(float))) return false;
        ptr = static_cast<float*>(p);
        return true;
    };

    if (load_head) {
        if (!upload_tensor(model->output_norm(), ctx->output_norm, ctx->allocs, err) ||
            !upload_tensor(model->output(), ctx->output, ctx->allocs, err)) {
            cuda_destroy(ctx);
            return nullptr;
        }
    }
    ctx->layers.resize((size_t) cfg.n_layers);
    for (int64_t l = layer_begin; l < layer_end; ++l) {
        const auto& src = model->layers()[(size_t) l];
        auto& dst = ctx->layers[(size_t) l];
        dst.kind = src.kind;
        bool ok = upload_tensor(src.attn_norm, dst.attn_norm, ctx->allocs, err);
        if (ok && src.kind == LayerKind::Mamba) {
            ctx->local_mamba_slot[(size_t) l] = (int32_t) ctx->local_mamba++;
            ok = upload_tensor(src.ssm_in, dst.ssm_in, ctx->allocs, err) &&
                 upload_tensor(src.ssm_conv1d_w, dst.ssm_conv1d_w, ctx->allocs, err) &&
                 upload_tensor(src.ssm_conv1d_b, dst.ssm_conv1d_b, ctx->allocs, err) &&
                 upload_tensor(src.ssm_dt_bias, dst.ssm_dt_bias, ctx->allocs, err) &&
                 upload_tensor(src.ssm_a, dst.ssm_a, ctx->allocs, err) &&
                 upload_tensor(src.ssm_d, dst.ssm_d, ctx->allocs, err) &&
                 upload_tensor(src.ssm_norm, dst.ssm_norm, ctx->allocs, err) &&
                 upload_tensor(src.ssm_out, dst.ssm_out, ctx->allocs, err);
        } else if (ok && src.kind == LayerKind::Moe) {
            ok = upload_tensor(src.ffn_gate_inp, dst.ffn_gate_inp, ctx->allocs, err) &&
                 upload_tensor(src.exp_probs_b, dst.exp_probs_b, ctx->allocs, err) &&
                 upload_tensor(src.ffn_up_exps, dst.ffn_up_exps, ctx->allocs, err) &&
                 upload_tensor(src.ffn_down_exps, dst.ffn_down_exps, ctx->allocs, err) &&
                 upload_tensor(src.ffn_up_shexp, dst.ffn_up_shexp, ctx->allocs, err) &&
                 upload_tensor(src.ffn_down_shexp, dst.ffn_down_shexp, ctx->allocs, err);
        } else if (ok && src.kind == LayerKind::Attention) {
            ctx->local_attn_slot[(size_t) l] = (int32_t) ctx->local_attn++;
            ok = upload_tensor(src.attn_q, dst.attn_q, ctx->allocs, err) &&
                 upload_tensor(src.attn_k, dst.attn_k, ctx->allocs, err) &&
                 upload_tensor(src.attn_v, dst.attn_v, ctx->allocs, err) &&
                 upload_tensor(src.attn_output, dst.attn_output, ctx->allocs, err);
        }
        if (!ok) {
            cuda_destroy(ctx);
            return nullptr;
        }
    }

    const size_t conv_elems = (size_t) (ctx->local_mamba * cfg.ssm_conv_dim * std::max<int64_t>(0, cfg.ssm_conv_kernel - 1));
    const size_t ssm_elems = (size_t) (ctx->local_mamba * cfg.ssm_num_heads * cfg.ssm_head_dim * cfg.ssm_state_size);
    const size_t kv_elems = (size_t) (ctx->local_attn * max_ctx * cfg.n_head_kv * cfg.head_dim);
    ctx->conv_bytes = conv_elems * sizeof(float);
    ctx->ssm_bytes = ssm_elems * sizeof(float);

    int64_t max_eff = std::max<int64_t>(cfg.expert_ff, 1);
    int64_t max_sff = std::max<int64_t>(cfg.shared_ff, 1);
    for (int64_t l = layer_begin; l < layer_end; ++l) {
        const auto& layer = model->layers()[(size_t) l];
        if (layer.kind == LayerKind::Moe) {
            max_eff = std::max(max_eff, layer.ffn_up_exps.ne1);
            if (layer.ffn_up_shexp.valid()) max_sff = std::max(max_sff, layer.ffn_up_shexp.ne1);
        }
    }
    const int64_t K_used = std::max<int64_t>(cfg.n_expert_used, 1);
    const int64_t max_act_dim = std::max({cfg.n_embd, cfg.ssm_inner_size, cfg.n_head * cfg.head_dim, max_sff, int64_t(32)});
    const size_t max_q8_act = (size_t) kMaxCudaBatch * (size_t) ((max_act_dim + 31) / 32);
    const size_t max_q8_moe = (size_t) kMaxCudaBatch * (size_t) K_used * (size_t) ((max_eff + 31) / 32);

    void *p_ids = nullptr, *p_q8a = nullptr, *p_q8m = nullptr, *p_ami = nullptr, *p_amt = nullptr;
    if (!alloc_f32(ctx->d_conv_state, std::max<size_t>(conv_elems, 1)) ||
        !alloc_f32(ctx->d_ssm_state, std::max<size_t>(ssm_elems, 1)) ||
        !alloc_f32(ctx->d_k_cache, std::max<size_t>(kv_elems, 1)) ||
        !alloc_f32(ctx->d_v_cache, std::max<size_t>(kv_elems, 1)) ||
        !alloc_f32(ctx->d_x, (size_t) kMaxCudaBatch * (size_t) cfg.n_embd) ||
        !alloc_f32(ctx->d_xn, (size_t) kMaxCudaBatch * (size_t) cfg.n_embd) ||
        !alloc_f32(ctx->d_mproj, (size_t) kMaxCudaBatch * (size_t) cfg.ssm_in_dim) ||
        !alloc_f32(ctx->d_mconv, (size_t) kMaxCudaBatch * (size_t) cfg.ssm_conv_dim) ||
        !alloc_f32(ctx->d_my, (size_t) kMaxCudaBatch * (size_t) cfg.ssm_inner_size) ||
        !alloc_f32(ctx->d_tmp, (size_t) cfg.n_embd) ||
        !alloc_f32(ctx->d_moe_down, (size_t) cfg.n_embd) ||
        !alloc_f32(ctx->d_k, (size_t) std::max<int64_t>(cfg.n_head_kv * cfg.head_dim, 1)) ||
        !alloc_f32(ctx->d_v, (size_t) std::max<int64_t>(cfg.n_head_kv * cfg.head_dim, 1)) ||
        !alloc_f32(ctx->d_router, (size_t) kMaxCudaBatch * (size_t) std::max<int64_t>(cfg.n_expert, 1)) ||
        !alloc_f32(ctx->d_moe_up, std::max<size_t>((size_t) kMaxCudaBatch * (size_t) (K_used * max_eff), (size_t) max_sff)) ||
        !alloc_f32(ctx->d_sh_up, (size_t) kMaxCudaBatch * (size_t) max_sff) ||
        !alloc_bytes(p_ids, (size_t) kMaxCudaBatch * (size_t) K_used * sizeof(int32_t)) ||
        !alloc_f32(ctx->d_topk_w, (size_t) kMaxCudaBatch * (size_t) K_used) ||
        !alloc_bytes(p_q8a, max_q8_act * sizeof(BlockQ8_0S)) ||
        !alloc_bytes(p_q8m, max_q8_moe * sizeof(BlockQ8_0S)) ||
        !alloc_f32(ctx->d_q, (size_t) kMaxCudaBatch * (size_t) std::max<int64_t>(cfg.n_head * cfg.head_dim, 1)) ||
        !alloc_f32(ctx->d_ctx, (size_t) kMaxCudaBatch * (size_t) std::max<int64_t>(cfg.n_head * cfg.head_dim, 1)) ||
        (load_head && (!alloc_f32(ctx->d_logits, (size_t) cfg.n_vocab) ||
                       !alloc_f32(ctx->d_am_val, 256) ||
                       !alloc_bytes(p_ami, 256 * sizeof(int32_t)) ||
                       !alloc_bytes(p_amt, sizeof(int32_t))))) {
        cuda_destroy(ctx);
        return nullptr;
    }
    ctx->d_topk_ids = static_cast<int32_t*>(p_ids);
    ctx->d_q8_act = static_cast<BlockQ8_0S*>(p_q8a);
    ctx->d_q8_moe = static_cast<BlockQ8_0S*>(p_q8m);
    ctx->d_am_idx = static_cast<int32_t*>(p_ami);
    ctx->d_am_tok = static_cast<int32_t*>(p_amt);

    if (cudaHostAlloc(&ctx->h_pin_x, (size_t) kMaxCudaBatch * (size_t) cfg.n_embd * sizeof(float), cudaHostAllocDefault) == cudaSuccess) {
        ctx->host_pinned.push_back(ctx->h_pin_x);
    }
    if (load_head) {
        if (cudaHostAlloc(&ctx->h_pin_logits, (size_t) cfg.n_vocab * sizeof(float), cudaHostAllocDefault) == cudaSuccess)
            ctx->host_pinned.push_back(ctx->h_pin_logits);
        if (cudaHostAlloc(&ctx->h_pin_tok, sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess)
            ctx->host_pinned.push_back(ctx->h_pin_tok);
    }

    cuda_reset(ctx);
    return ctx;
}

void cuda_destroy(CudaContext* ctx) {
    if (!ctx) return;
    for (void* p : ctx->allocs) cudaFree(p);
    for (void* p : ctx->host_pinned) cudaFreeHost(p);
    delete ctx;
}

void cuda_reset(CudaContext* ctx) {
    if (!ctx) return;
    if (ctx->conv_bytes) cudaMemset(ctx->d_conv_state, 0, ctx->conv_bytes);
    if (ctx->ssm_bytes) cudaMemset(ctx->d_ssm_state, 0, ctx->ssm_bytes);
}

bool cuda_snapshot(const CudaContext* ctx, std::vector<float>& conv_out, std::vector<float>& ssm_out) {
    if (!ctx) return false;
    conv_out.resize(ctx->conv_bytes / sizeof(float));
    ssm_out.resize(ctx->ssm_bytes / sizeof(float));
    if (ctx->conv_bytes && cudaMemcpy(conv_out.data(), ctx->d_conv_state, ctx->conv_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    if (ctx->ssm_bytes && cudaMemcpy(ssm_out.data(), ctx->d_ssm_state, ctx->ssm_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    return true;
}

bool cuda_restore(CudaContext* ctx, const std::vector<float>& conv_in, const std::vector<float>& ssm_in) {
    if (!ctx) return false;
    if (conv_in.size() * sizeof(float) != ctx->conv_bytes || ssm_in.size() * sizeof(float) != ctx->ssm_bytes)
        return false;
    if (ctx->conv_bytes && cudaMemcpy(ctx->d_conv_state, conv_in.data(), ctx->conv_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    if (ctx->ssm_bytes && cudaMemcpy(ctx->d_ssm_state, ssm_in.data(), ctx->ssm_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    return true;
}

static void quantize_if_needed_batch(const DevTensor& w, const float* d_in, BlockQ8_0S* d_out, int K, int B) {
    if (w.type == strata::quant::Type::Q4_0 || w.type == strata::quant::Type::Q8_0) {
        const int nb = (K >> 5) * B;
        k_quantize_q8_0s<<<(nb + 3) / 4, 128>>>(d_in, d_out, nb);
    }
}

static bool cuda_run_layers_batch(CudaContext* ctx, int64_t pos0, int B, std::string& err) {
    const auto& cfg = ctx->model->config();
    const int D = (int) cfg.n_embd;
    const int nb_D = D >> 5;

    for (int64_t l = ctx->layer_begin; l < ctx->layer_end; ++l) {
        const auto& dl = ctx->layers[(size_t) l];
        k_rmsnorm_batch<<<B, 256, 32 * sizeof(float)>>>(ctx->d_x, static_cast<const float*>(dl.attn_norm.ptr), ctx->d_xn, D, cfg.rms_eps);

        if (dl.kind == LayerKind::Mamba) {
            quantize_if_needed_batch(dl.ssm_in, ctx->d_xn, ctx->d_q8_act, D, B);
            if (!launch_gemm_batch(dl.ssm_in, ctx->d_xn, ctx->d_q8_act, ctx->d_mproj, B, false, false, err)) return false;

            const int slot = ctx->local_mamba_slot[(size_t) l];
            const size_t cst_off = (size_t) slot * (size_t) (cfg.ssm_conv_dim * (cfg.ssm_conv_kernel - 1));
            const size_t sst_off = (size_t) slot * (size_t) (cfg.ssm_num_heads * cfg.ssm_head_dim * cfg.ssm_state_size);
            const int conv_dim = (int) cfg.ssm_conv_dim;

            k_mamba_conv_silu_batch<<<(conv_dim + 255) / 256, 256>>>(
                ctx->d_mproj, (int) cfg.ssm_in_dim, (int) cfg.ssm_inner_size,
                ctx->d_conv_state + cst_off,
                static_cast<const float*>(dl.ssm_conv1d_w.ptr),
                static_cast<const float*>(dl.ssm_conv1d_b.ptr),
                ctx->d_mconv, conv_dim, (int) cfg.ssm_conv_kernel, B);

            k_mamba_ssm_batch_coalesced<<<(int) cfg.ssm_num_heads, (int) cfg.ssm_head_dim>>>(
                ctx->d_mconv, conv_dim, ctx->d_mproj, (int) cfg.ssm_in_dim, (int) cfg.ssm_inner_size,
                static_cast<const float*>(dl.ssm_dt_bias.ptr),
                static_cast<const float*>(dl.ssm_a.ptr),
                static_cast<const float*>(dl.ssm_d.ptr),
                ctx->d_ssm_state + sst_off, ctx->d_my,
                (int) cfg.ssm_num_heads, (int) cfg.ssm_head_dim, (int) cfg.ssm_state_size, (int) cfg.ssm_group_count, B);

            k_mamba_gated_rmsnorm_batch<<<dim3((int) cfg.ssm_group_count, B), 256>>>(
                ctx->d_my, (int) cfg.ssm_inner_size, ctx->d_mproj, (int) cfg.ssm_in_dim,
                static_cast<const float*>(dl.ssm_norm.ptr),
                (int) cfg.ssm_group_count, (int) (cfg.ssm_inner_size / cfg.ssm_group_count), cfg.rms_eps);

            quantize_if_needed_batch(dl.ssm_out, ctx->d_my, ctx->d_q8_act, (int) cfg.ssm_inner_size, B);
            if (!launch_gemm_batch(dl.ssm_out, ctx->d_my, ctx->d_q8_act, ctx->d_x, B, false, true, err)) return false;
        } else if (dl.kind == LayerKind::Moe) {
            const bool need_q8 = (dl.ffn_gate_inp.type != strata::quant::Type::F32) ||
                                 (dl.ffn_up_exps.type != strata::quant::Type::F32) ||
                                 (dl.ffn_up_shexp.ptr && dl.ffn_up_shexp.type != strata::quant::Type::F32);
            if (need_q8) k_quantize_q8_0s<<<(B * nb_D + 3) / 4, 128>>>(ctx->d_xn, ctx->d_q8_act, B * nb_D);

            if (!launch_gemm_batch(dl.ffn_gate_inp, ctx->d_xn, ctx->d_q8_act, ctx->d_router, B, false, false, err)) return false;
            const int K = (int) cfg.n_expert_used;
            k_moe_topk_router_batch<<<B, 128>>>(
                ctx->d_router, static_cast<const float*>(dl.exp_probs_b.ptr),
                ctx->d_topk_ids, ctx->d_topk_w, (int) cfg.n_expert, K,
                cfg.expert_weights_norm, cfg.expert_weights_scale);

            const int eff = (int) dl.ffn_up_exps.ne1;
            const dim3 up_grid((eff + 3) / 4, K, B);
            if (dl.ffn_up_exps.type == strata::quant::Type::Q4_0) {
                k_moe_up_relu2_q4_0_batch<<<up_grid, 128>>>(
                    static_cast<const uint8_t*>(dl.ffn_up_exps.ptr), dl.ffn_up_exps.slice_bytes,
                    dl.ffn_up_exps.row_bytes, ctx->d_topk_ids, ctx->d_q8_act, ctx->d_moe_up, eff, nb_D, K);
            } else if (dl.ffn_up_exps.type == strata::quant::Type::Q8_0) {
                k_moe_up_relu2_q8_0_batch<<<up_grid, 128>>>(
                    static_cast<const uint8_t*>(dl.ffn_up_exps.ptr), dl.ffn_up_exps.slice_bytes,
                    dl.ffn_up_exps.row_bytes, ctx->d_topk_ids, ctx->d_q8_act, ctx->d_moe_up, eff, nb_D, K);
            } else if (dl.ffn_up_exps.type == strata::quant::Type::F32) {
                k_moe_up_relu2_f32_batch<<<up_grid, 128>>>(
                    static_cast<const float*>(dl.ffn_up_exps.ptr), (size_t) eff * (size_t) D,
                    ctx->d_topk_ids, ctx->d_xn, ctx->d_moe_up, eff, D, K);
            } else {
                err = "nemotron3 cuda: unsupported ffn_up_exps quant type";
                return false;
            }

            if (dl.ffn_up_shexp.ptr && dl.ffn_down_shexp.ptr) {
                if (!launch_gemm_batch(dl.ffn_up_shexp, ctx->d_xn, ctx->d_q8_act, ctx->d_sh_up, B, true, false, err))
                    return false;
            }

            const int nb_eff = eff >> 5;
            const dim3 dn_grid((D + 3) / 4, B);
            if (dl.ffn_down_exps.type == strata::quant::Type::Q4_0) {
                k_quantize_q8_0s<<<(B * K * nb_eff + 3) / 4, 128>>>(ctx->d_moe_up, ctx->d_q8_moe, B * K * nb_eff);
                k_moe_down_accum_q4_0_batch<<<dn_grid, 128>>>(
                    static_cast<const uint8_t*>(dl.ffn_down_exps.ptr), dl.ffn_down_exps.slice_bytes,
                    dl.ffn_down_exps.row_bytes, ctx->d_topk_ids, ctx->d_topk_w, ctx->d_q8_moe, ctx->d_x, D, nb_eff, K);
            } else if (dl.ffn_down_exps.type == strata::quant::Type::Q8_0) {
                k_quantize_q8_0s<<<(B * K * nb_eff + 3) / 4, 128>>>(ctx->d_moe_up, ctx->d_q8_moe, B * K * nb_eff);
                k_moe_down_accum_q8_0_batch<<<dn_grid, 128>>>(
                    static_cast<const uint8_t*>(dl.ffn_down_exps.ptr), dl.ffn_down_exps.slice_bytes,
                    dl.ffn_down_exps.row_bytes, ctx->d_topk_ids, ctx->d_topk_w, ctx->d_q8_moe, ctx->d_x, D, nb_eff, K);
            } else if (dl.ffn_down_exps.type == strata::quant::Type::F32) {
                k_moe_down_accum_f32_batch<<<dn_grid, 128>>>(
                    static_cast<const float*>(dl.ffn_down_exps.ptr), (size_t) D * (size_t) eff,
                    ctx->d_topk_ids, ctx->d_topk_w, ctx->d_moe_up, ctx->d_x, D, eff, K);
            } else {
                err = "nemotron3 cuda: unsupported ffn_down_exps quant type";
                return false;
            }

            if (dl.ffn_up_shexp.ptr && dl.ffn_down_shexp.ptr) {
                const int sff = (int) dl.ffn_up_shexp.ne1;
                quantize_if_needed_batch(dl.ffn_down_shexp, ctx->d_sh_up, ctx->d_q8_act, sff, B);
                if (!launch_gemm_batch(dl.ffn_down_shexp, ctx->d_sh_up, ctx->d_q8_act, ctx->d_x, B, false, true, err))
                    return false;
            }
            N3_CUDA_CHECK(cudaGetLastError());
        } else if (dl.kind == LayerKind::Attention) {
            const bool need_q8 = (dl.attn_q.type != strata::quant::Type::F32) ||
                                 (dl.attn_k.type != strata::quant::Type::F32) ||
                                 (dl.attn_v.type != strata::quant::Type::F32);
            if (need_q8) k_quantize_q8_0s<<<(B * nb_D + 3) / 4, 128>>>(ctx->d_xn, ctx->d_q8_act, B * nb_D);

            const int slot = ctx->local_attn_slot[(size_t) l];
            const size_t kv_stride = (size_t) (cfg.n_head_kv * cfg.head_dim);
            const size_t loff = (size_t) slot * (size_t) ctx->max_ctx * kv_stride;
            const size_t poff = loff + (size_t) pos0 * kv_stride;

            // Project K and V directly into contiguous KV cache [pos0 .. pos0+B) (zero D2D cudaMemcpy!)
            if (!launch_gemm_batch(dl.attn_q, ctx->d_xn, ctx->d_q8_act, ctx->d_q, B, false, false, err) ||
                !launch_gemm_batch(dl.attn_k, ctx->d_xn, ctx->d_q8_act, ctx->d_k_cache + poff, B, false, false, err) ||
                !launch_gemm_batch(dl.attn_v, ctx->d_xn, ctx->d_q8_act, ctx->d_v_cache + poff, B, false, false, err))
                return false;

            k_nope_attn_batch_reg<<<dim3((int) cfg.n_head, B), 128>>>(
                ctx->d_q, ctx->d_k_cache + loff, ctx->d_v_cache + loff,
                ctx->d_ctx, (int) pos0, (int) cfg.n_head, (int) cfg.n_head_kv, (int) cfg.head_dim);
            N3_CUDA_CHECK(cudaGetLastError());
            quantize_if_needed_batch(dl.attn_output, ctx->d_ctx, ctx->d_q8_act, (int) (cfg.n_head * cfg.head_dim), B);
            if (!launch_gemm_batch(dl.attn_output, ctx->d_ctx, ctx->d_q8_act, ctx->d_x, B, false, true, err)) return false;
        }
    }
    return true;
}

static bool cuda_run_layers_legacy(CudaContext* ctx, int64_t pos, std::string& err) {
    const auto& cfg = ctx->model->config();
    const int D = (int) cfg.n_embd;
    std::vector<float> h_router((size_t) std::max<int64_t>(cfg.n_expert, 1));

    for (int64_t l = ctx->layer_begin; l < ctx->layer_end; ++l) {
        const auto& dl = ctx->layers[(size_t) l];
        const auto& hl = ctx->model->layers()[(size_t) l];
        k_rmsnorm_legacy<<<1, 256, 32 * sizeof(float)>>>(ctx->d_x, static_cast<const float*>(dl.attn_norm.ptr), ctx->d_xn, D, cfg.rms_eps);

        if (dl.kind == LayerKind::Mamba) {
            if (!launch_matvec_legacy(dl.ssm_in, ctx->d_xn, ctx->d_mproj, 0, err)) return false;
            const int slot = ctx->local_mamba_slot[(size_t) l];
            const size_t cst_off = (size_t) slot * (size_t) (cfg.ssm_conv_dim * (cfg.ssm_conv_kernel - 1));
            const size_t sst_off = (size_t) slot * (size_t) (cfg.ssm_num_heads * cfg.ssm_head_dim * cfg.ssm_state_size);
            const int conv_dim = (int) cfg.ssm_conv_dim;
            k_mamba_conv_silu_legacy<<<(conv_dim + 255) / 256, 256>>>(
                ctx->d_mproj + cfg.ssm_inner_size, ctx->d_conv_state + cst_off,
                static_cast<const float*>(dl.ssm_conv1d_w.ptr),
                static_cast<const float*>(dl.ssm_conv1d_b.ptr),
                ctx->d_mconv, conv_dim, (int) cfg.ssm_conv_kernel);
            k_mamba_ssm_step_legacy<<<(int) cfg.ssm_num_heads, (int) cfg.ssm_head_dim>>>(
                ctx->d_mconv,
                ctx->d_mconv + cfg.ssm_inner_size,
                ctx->d_mconv + cfg.ssm_inner_size + cfg.ssm_group_count * cfg.ssm_state_size,
                ctx->d_mproj + cfg.ssm_inner_size + cfg.ssm_conv_dim,
                static_cast<const float*>(dl.ssm_dt_bias.ptr),
                static_cast<const float*>(dl.ssm_a.ptr),
                static_cast<const float*>(dl.ssm_d.ptr),
                ctx->d_ssm_state + sst_off, ctx->d_my,
                (int) cfg.ssm_num_heads, (int) cfg.ssm_head_dim, (int) cfg.ssm_state_size, (int) cfg.ssm_group_count);
            k_mamba_gated_rmsnorm_legacy<<<(int) cfg.ssm_group_count, 256>>>(
                ctx->d_my, ctx->d_mproj, static_cast<const float*>(dl.ssm_norm.ptr),
                (int) cfg.ssm_group_count, (int) (cfg.ssm_inner_size / cfg.ssm_group_count), cfg.rms_eps);
            if (!launch_matvec_legacy(dl.ssm_out, ctx->d_my, ctx->d_tmp, 0, err)) return false;
            k_add_scaled_legacy<<<(D + 255) / 256, 256>>>(ctx->d_x, ctx->d_tmp, 1.0f, D);
        } else if (dl.kind == LayerKind::Moe) {
            if (!launch_matvec_legacy(dl.ffn_gate_inp, ctx->d_xn, ctx->d_router, 0, err)) return false;
            N3_CUDA_CHECK(cudaMemcpy(h_router.data(), ctx->d_router, (size_t) cfg.n_expert * sizeof(float), cudaMemcpyDeviceToHost));
            const float* bias = hl.exp_probs_b.valid() ? reinterpret_cast<const float*>(hl.exp_probs_b.data) : nullptr;
            std::vector<float> scores((size_t) cfg.n_expert), choice((size_t) cfg.n_expert);
            std::vector<int32_t> ord((size_t) cfg.n_expert);
            for (int64_t e = 0; e < cfg.n_expert; ++e) {
                scores[(size_t) e] = 1.0f / (1.0f + std::exp(-h_router[(size_t) e]));
                choice[(size_t) e] = scores[(size_t) e] + (bias ? bias[e] : 0.0f);
                ord[(size_t) e] = (int32_t) e;
            }
            const int64_t K = cfg.n_expert_used;
            std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](int32_t a, int32_t b) {
                return choice[(size_t) a] > choice[(size_t) b] || (choice[(size_t) a] == choice[(size_t) b] && a < b);
            });
            float sum_w = 0.0f;
            for (int64_t k = 0; k < K; ++k) sum_w += scores[(size_t) ord[(size_t) k]];
            const float denom = cfg.expert_weights_norm ? (sum_w + 1e-20f) : 1.0f;
            for (int64_t k = 0; k < K; ++k) {
                const int32_t e = ord[(size_t) k];
                const float w = (scores[(size_t) e] / denom) * cfg.expert_weights_scale;
                if (!launch_matvec_legacy(dl.ffn_up_exps, ctx->d_xn, ctx->d_moe_up, e, err)) return false;
                const int eff = (int) dl.ffn_up_exps.ne1;
                k_relu2_legacy<<<(eff + 255) / 256, 256>>>(ctx->d_moe_up, eff);
                if (!launch_matvec_legacy(dl.ffn_down_exps, ctx->d_moe_up, ctx->d_moe_down, e, err)) return false;
                k_add_scaled_legacy<<<(D + 255) / 256, 256>>>(ctx->d_x, ctx->d_moe_down, w, D);
            }
            if (dl.ffn_up_shexp.ptr && dl.ffn_down_shexp.ptr) {
                if (!launch_matvec_legacy(dl.ffn_up_shexp, ctx->d_xn, ctx->d_moe_up, 0, err)) return false;
                const int sff = (int) dl.ffn_up_shexp.ne1;
                k_relu2_legacy<<<(sff + 255) / 256, 256>>>(ctx->d_moe_up, sff);
                if (!launch_matvec_legacy(dl.ffn_down_shexp, ctx->d_moe_up, ctx->d_moe_down, 0, err)) return false;
                k_add_scaled_legacy<<<(D + 255) / 256, 256>>>(ctx->d_x, ctx->d_moe_down, 1.0f, D);
            }
        } else if (dl.kind == LayerKind::Attention) {
            if (!launch_matvec_legacy(dl.attn_q, ctx->d_xn, ctx->d_q, 0, err) ||
                !launch_matvec_legacy(dl.attn_k, ctx->d_xn, ctx->d_k, 0, err) ||
                !launch_matvec_legacy(dl.attn_v, ctx->d_xn, ctx->d_v, 0, err)) return false;
            const int slot = ctx->local_attn_slot[(size_t) l];
            const size_t kv_stride = (size_t) (cfg.n_head_kv * cfg.head_dim);
            const size_t loff = (size_t) slot * (size_t) ctx->max_ctx * kv_stride;
            const size_t poff = loff + (size_t) pos * kv_stride;
            N3_CUDA_CHECK(cudaMemcpy(ctx->d_k_cache + poff, ctx->d_k, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice));
            N3_CUDA_CHECK(cudaMemcpy(ctx->d_v_cache + poff, ctx->d_v, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice));
            k_nope_attn_step_legacy<<<(int) cfg.n_head, 128>>>(
                ctx->d_q, ctx->d_k_cache + loff, ctx->d_v_cache + loff,
                ctx->d_ctx, (int) pos, (int) cfg.n_head, (int) cfg.n_head_kv, (int) cfg.head_dim);
            N3_CUDA_CHECK(cudaGetLastError());
            if (!launch_matvec_legacy(dl.attn_output, ctx->d_ctx, ctx->d_tmp, 0, err)) return false;
            k_add_scaled_legacy<<<(D + 255) / 256, 256>>>(ctx->d_x, ctx->d_tmp, 1.0f, D);
        }
    }
    return true;
}

static bool cuda_run_head_from_ptr(CudaContext* ctx, const float* d_h_last, float* host_logits, std::string& err) {
    const auto& cfg = ctx->model->config();
    const int D = (int) cfg.n_embd;
    if (!ctx->fast) {
        k_rmsnorm_legacy<<<1, 256, 32 * sizeof(float)>>>(d_h_last, static_cast<const float*>(ctx->output_norm.ptr), ctx->d_xn, D, cfg.rms_eps);
        if (!launch_matvec_legacy(ctx->output, ctx->d_xn, ctx->d_logits, 0, err)) return false;
    } else {
        k_rmsnorm_batch<<<1, 256, 32 * sizeof(float)>>>(d_h_last, static_cast<const float*>(ctx->output_norm.ptr), ctx->d_xn, D, cfg.rms_eps);
        quantize_if_needed_batch(ctx->output, ctx->d_xn, ctx->d_q8_act, D, 1);
        if (!launch_gemm_batch(ctx->output, ctx->d_xn, ctx->d_q8_act, ctx->d_logits, 1, false, false, err)) return false;
    }
    if (ctx->h_pin_logits) {
        N3_CUDA_CHECK(cudaMemcpy(ctx->h_pin_logits, ctx->d_logits, (size_t) cfg.n_vocab * sizeof(float), cudaMemcpyDeviceToHost));
        std::memcpy(host_logits, ctx->h_pin_logits, (size_t) cfg.n_vocab * sizeof(float));
    } else {
        N3_CUDA_CHECK(cudaMemcpy(host_logits, ctx->d_logits, (size_t) cfg.n_vocab * sizeof(float), cudaMemcpyDeviceToHost));
    }
    return true;
}

bool cuda_compute_head(CudaContext* ctx, const float* host_h, float* host_logits, std::string& err) {
    if (!ctx || !ctx->load_head || !ctx->d_logits) {
        err = "nemotron3 cuda: head not loaded";
        return false;
    }
    const int D = (int) ctx->model->config().n_embd;
    if (ctx->h_pin_x) {
        std::memcpy(ctx->h_pin_x, host_h, (size_t) D * sizeof(float));
        N3_CUDA_CHECK(cudaMemcpy(ctx->d_x, ctx->h_pin_x, (size_t) D * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        N3_CUDA_CHECK(cudaMemcpy(ctx->d_x, host_h, (size_t) D * sizeof(float), cudaMemcpyHostToDevice));
    }
    return cuda_run_head_from_ptr(ctx, ctx->d_x, host_logits, err);
}

static bool cuda_run_head_argmax_from_ptr(CudaContext* ctx, const float* d_h_last, int32_t& out_token, std::string& err) {
    const auto& cfg = ctx->model->config();
    const int D = (int) cfg.n_embd;
    if (!ctx->fast) {
        k_rmsnorm_legacy<<<1, 256, 32 * sizeof(float)>>>(d_h_last, static_cast<const float*>(ctx->output_norm.ptr), ctx->d_xn, D, cfg.rms_eps);
        if (!launch_matvec_legacy(ctx->output, ctx->d_xn, ctx->d_logits, 0, err)) return false;
    } else {
        k_rmsnorm_batch<<<1, 256, 32 * sizeof(float)>>>(d_h_last, static_cast<const float*>(ctx->output_norm.ptr), ctx->d_xn, D, cfg.rms_eps);
        quantize_if_needed_batch(ctx->output, ctx->d_xn, ctx->d_q8_act, D, 1);
        if (!launch_gemm_batch(ctx->output, ctx->d_xn, ctx->d_q8_act, ctx->d_logits, 1, false, false, err)) return false;
    }
    k_argmax_stage1<<<256, 256>>>(ctx->d_logits, (int) cfg.n_vocab, ctx->d_am_val, ctx->d_am_idx);
    k_argmax_stage2<<<1, 1>>>(ctx->d_am_val, ctx->d_am_idx, 256, ctx->d_am_tok);
    if (ctx->h_pin_tok) {
        N3_CUDA_CHECK(cudaMemcpy(ctx->h_pin_tok, ctx->d_am_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
        out_token = *ctx->h_pin_tok;
    } else {
        N3_CUDA_CHECK(cudaMemcpy(&out_token, ctx->d_am_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
    }
    return true;
}

bool cuda_compute_head_argmax(CudaContext* ctx, const float* host_h, int32_t& out_token, std::string& err) {
    if (!ctx || !ctx->load_head || !ctx->d_logits) {
        err = "nemotron3 cuda: head not loaded";
        return false;
    }
    const int D = (int) ctx->model->config().n_embd;
    if (ctx->h_pin_x) {
        std::memcpy(ctx->h_pin_x, host_h, (size_t) D * sizeof(float));
        N3_CUDA_CHECK(cudaMemcpy(ctx->d_x, ctx->h_pin_x, (size_t) D * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        N3_CUDA_CHECK(cudaMemcpy(ctx->d_x, host_h, (size_t) D * sizeof(float), cudaMemcpyHostToDevice));
    }
    return cuda_run_head_argmax_from_ptr(ctx, ctx->d_x, out_token, err);
}

bool cuda_forward_hidden(CudaContext* ctx, float* host_h, int64_t pos0, int64_t count,
                         bool compute_logits, float* host_logits, std::string& err) {
    const int D = (int) ctx->model->config().n_embd;
    if (!ctx->fast) {
        const size_t row_bytes = (size_t) D * sizeof(float);
        for (int64_t t = 0; t < count; ++t) {
            float* row = host_h + (size_t) t * (size_t) D;
            if (ctx->h_pin_x) {
                std::memcpy(ctx->h_pin_x, row, row_bytes);
                N3_CUDA_CHECK(cudaMemcpy(ctx->d_x, ctx->h_pin_x, row_bytes, cudaMemcpyHostToDevice));
            } else {
                N3_CUDA_CHECK(cudaMemcpy(ctx->d_x, row, row_bytes, cudaMemcpyHostToDevice));
            }
            if (!cuda_run_layers_legacy(ctx, pos0 + t, err)) return false;
            if (ctx->h_pin_x) {
                N3_CUDA_CHECK(cudaMemcpy(ctx->h_pin_x, ctx->d_x, row_bytes, cudaMemcpyDeviceToHost));
                std::memcpy(row, ctx->h_pin_x, row_bytes);
            } else {
                N3_CUDA_CHECK(cudaMemcpy(row, ctx->d_x, row_bytes, cudaMemcpyDeviceToHost));
            }
            if (compute_logits && host_logits && ctx->load_head && t + 1 == count) {
                if (!cuda_run_head_from_ptr(ctx, ctx->d_x, host_logits, err)) return false;
            }
        }
        return true;
    }
    int64_t off = 0;
    while (off < count) {
        const int B = (int) std::min<int64_t>(kMaxCudaBatch, count - off);
        float* chunk = host_h + (size_t) off * (size_t) D;
        const size_t bytes = (size_t) B * (size_t) D * sizeof(float);
        if (ctx->h_pin_x) {
            std::memcpy(ctx->h_pin_x, chunk, bytes);
            N3_CUDA_CHECK(cudaMemcpy(ctx->d_x, ctx->h_pin_x, bytes, cudaMemcpyHostToDevice));
        } else {
            N3_CUDA_CHECK(cudaMemcpy(ctx->d_x, chunk, bytes, cudaMemcpyHostToDevice));
        }
        if (!cuda_run_layers_batch(ctx, pos0 + off, B, err)) return false;
        if (ctx->h_pin_x) {
            N3_CUDA_CHECK(cudaMemcpy(ctx->h_pin_x, ctx->d_x, bytes, cudaMemcpyDeviceToHost));
            std::memcpy(chunk, ctx->h_pin_x, bytes);
        } else {
            N3_CUDA_CHECK(cudaMemcpy(chunk, ctx->d_x, bytes, cudaMemcpyDeviceToHost));
        }
        off += B;
        if (compute_logits && host_logits && ctx->load_head && off == count) {
            if (!cuda_run_head_from_ptr(ctx, ctx->d_x + (size_t) (B - 1) * (size_t) D, host_logits, err)) return false;
        }
    }
    return true;
}

bool cuda_forward_token(CudaContext* ctx, int32_t token_id, int64_t pos, bool compute_logits,
                        float* host_logits, std::string& err) {
    const auto& cfg = ctx->model->config();
    const int D = (int) cfg.n_embd;
    float* h_emb = ctx->h_pin_x;
    std::vector<float> fallback_emb;
    if (!h_emb) {
        fallback_emb.resize((size_t) D);
        h_emb = fallback_emb.data();
    }
    const auto& emb = ctx->model->token_embd();
    const int64_t row = std::clamp<int64_t>(token_id, 0, emb.ne1 - 1);
    if (emb.type == strata::quant::Type::F32) {
        std::memcpy(h_emb, emb.row(row), (size_t) D * sizeof(float));
    } else if (emb.type == strata::quant::Type::F16) {
        const auto* h = reinterpret_cast<const uint16_t*>(emb.row(row));
        for (int i = 0; i < D; ++i) h_emb[i] = strata::quant::fp16_to_fp32(h[i]);
    } else if (emb.type == strata::quant::Type::BF16) {
        const auto* b = reinterpret_cast<const uint16_t*>(emb.row(row));
        for (int i = 0; i < D; ++i) {
            uint32_t u = (uint32_t) b[i] << 16;
            std::memcpy(&h_emb[i], &u, sizeof(float));
        }
    } else if (!strata::quant::dequant_row(emb.type, emb.row(row), h_emb, D)) {
        err = "nemotron3 cuda: unsupported embedding tensor type";
        return false;
    }
    N3_CUDA_CHECK(cudaMemcpy(ctx->d_x, h_emb, (size_t) D * sizeof(float), cudaMemcpyHostToDevice));
    if (!ctx->fast) {
        if (!cuda_run_layers_legacy(ctx, pos, err)) return false;
    } else {
        if (!cuda_run_layers_batch(ctx, pos, 1, err)) return false;
    }

    if (compute_logits && host_logits && ctx->load_head) {
        return cuda_run_head_from_ptr(ctx, ctx->d_x, host_logits, err);
    }
    return true;
}

bool cuda_forward_token_argmax(CudaContext* ctx, int32_t token_id, int64_t pos, int32_t& out_token, std::string& err) {
    if (!ctx || !ctx->load_head || !ctx->d_logits) {
        err = "nemotron3 cuda: head not loaded";
        return false;
    }
    if (!cuda_forward_token(ctx, token_id, pos, false, nullptr, err)) return false;
    return cuda_run_head_argmax_from_ptr(ctx, ctx->d_x, out_token, err);
}

}  // namespace strata::nemotron3
