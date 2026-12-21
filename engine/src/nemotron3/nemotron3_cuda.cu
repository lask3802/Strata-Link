// engine/src/nemotron3/nemotron3_cuda.cu - Opt-in CUDA backend for Nemotron Cascade 3 (nemotron_h_moe).
//
// Resident GPU weights for F32 / F16 / Q4_0 / Q8_0 tensors + exact FP32 Mamba-2, ReLU^2 MoE, and NoPE GQA kernels.
// Opt-in via -DNEMOTRON3_CUDA=ON and --cuda at runtime; default CPU path is unaffected.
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

__device__ __forceinline__ float d_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float d_relu2(float x) { return x > 0.0f ? x * x : 0.0f; }

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__global__ void k_rmsnorm(const float* x, const float* w, float* out, int n, float eps) {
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

__global__ void k_matvec_f32(const float* W, const float* x, float* y, int M, int K) {
    int r = blockIdx.x;
    if (r >= M) return;
    const float* wr = W + (size_t) r * (size_t) K;
    float s = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) s += wr[i] * x[i];
    s = warp_sum(s);
    __shared__ float sh[32];
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        int nw = (blockDim.x + 31) >> 5;
        float v = threadIdx.x < nw ? sh[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) y[r] = v;
    }
}

__global__ void k_matvec_q4_0(const uint8_t* W, size_t row_bytes, const float* x, float* y, int M, int K) {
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
    s = warp_sum(s);
    __shared__ float sh[32];
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        int nw = (blockDim.x + 31) >> 5;
        float v = threadIdx.x < nw ? sh[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) y[r] = v;
    }
}

__global__ void k_matvec_q8_0(const uint8_t* W, size_t row_bytes, const float* x, float* y, int M, int K) {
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
    s = warp_sum(s);
    __shared__ float sh[32];
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        int nw = (blockDim.x + 31) >> 5;
        float v = threadIdx.x < nw ? sh[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) y[r] = v;
    }
}

__global__ void k_mamba_conv_silu(const float* xBC_in, float* conv_state, const float* conv_w,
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

__global__ void k_mamba_ssm_step(const float* x_act, const float* B_act, const float* C_act,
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

__global__ void k_mamba_gated_rmsnorm(float* y, const float* z, const float* w,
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

__global__ void k_relu2(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = d_relu2(x[i]);
}

__global__ void k_add_scaled(float* dst, const float* src, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += scale * src[i];
}

__global__ void k_nope_attn_step(const float* q, const float* k_cache, const float* v_cache,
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
        dot = warp_sum(dot);
        if ((threadIdx.x & 31) == 0) s_dot[threadIdx.x >> 5] = dot;
        __syncthreads();
        if (threadIdx.x < 32) {
            int nw = (blockDim.x + 31) >> 5;
            float v = threadIdx.x < nw ? s_dot[threadIdx.x] : 0.0f;
            v = warp_sum(v);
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

bool launch_matvec(const DevTensor& w, const float* d_x, float* d_y, int64_t slice, std::string& err) {
    const uint8_t* base = static_cast<const uint8_t*>(w.ptr) + (size_t) slice * w.slice_bytes;
    const int M = (int) w.ne1;
    const int K = (int) w.ne0;
    if (w.type == strata::quant::Type::F32) {
        k_matvec_f32<<<M, 256>>>(reinterpret_cast<const float*>(base), d_x, d_y, M, K);
    } else if (w.type == strata::quant::Type::Q4_0) {
        k_matvec_q4_0<<<M, 128>>>(base, w.row_bytes, d_x, d_y, M, K);
    } else if (w.type == strata::quant::Type::Q8_0) {
        k_matvec_q8_0<<<M, 128>>>(base, w.row_bytes, d_x, d_y, M, K);
    } else {
        err = "nemotron3 cuda: unsupported weight quant type for GPU matvec";
        return false;
    }
    N3_CUDA_CHECK(cudaGetLastError());
    return true;
}

}  // namespace

struct DevLayer {
    LayerKind kind;
    DevTensor attn_norm;
    DevTensor ssm_in, ssm_conv1d_w, ssm_conv1d_b, ssm_dt_bias, ssm_a, ssm_d, ssm_norm, ssm_out;
    DevTensor ffn_gate_inp, ffn_up_exps, ffn_down_exps, ffn_up_shexp, ffn_down_shexp;
    DevTensor attn_q, attn_k, attn_v, attn_output;
};

struct CudaContext {
    const Nemotron3Model* model = nullptr;
    int64_t max_ctx = 0;
    std::vector<void*> allocs;
    DevTensor output_norm, output;
    std::vector<DevLayer> layers;

    float* d_conv_state = nullptr;
    float* d_ssm_state = nullptr;
    float* d_k_cache = nullptr;
    float* d_v_cache = nullptr;
    size_t conv_bytes = 0, ssm_bytes = 0;

    float *d_x = nullptr, *d_xn = nullptr, *d_mproj = nullptr, *d_mconv = nullptr, *d_my = nullptr, *d_tmp = nullptr;
    float *d_router = nullptr, *d_moe_up = nullptr, *d_moe_down = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_ctx = nullptr, *d_logits = nullptr;
};

CudaContext* cuda_create(const Nemotron3Model* model, int64_t max_ctx, int device, std::string& err) {
    if (cudaSetDevice(device) != cudaSuccess) {
        err = "nemotron3 cuda: cudaSetDevice failed";
        return nullptr;
    }
    const auto& cfg = model->config();
    if (cfg.use_rope || cfg.n_mlp > 0 || cfg.n_expert_group > 1 ||
        model->output_norm().type != strata::quant::Type::F32) {
        err = "nemotron3 cuda: unsupported layer kind, RoPE, group routing, or non-F32 output_norm";
        return nullptr;
    }
    for (const auto& layer : model->layers()) {
        if (layer.attn_norm.type != strata::quant::Type::F32) {
            err = "nemotron3 cuda: expected F32 attn_norm";
            return nullptr;
        }
    }
    auto* ctx = new CudaContext();
    ctx->model = model;
    ctx->max_ctx = max_ctx;

    auto alloc_f32 = [&](float*& ptr, size_t n) -> bool {
        void* p = nullptr;
        if (cudaMalloc(&p, n * sizeof(float)) != cudaSuccess) {
            err = "nemotron3 cuda: OOM allocating device buffer";
            return false;
        }
        ctx->allocs.push_back(p);
        ptr = static_cast<float*>(p);
        return true;
    };

    if (!upload_tensor(model->output_norm(), ctx->output_norm, ctx->allocs, err) ||
        !upload_tensor(model->output(), ctx->output, ctx->allocs, err)) {
        cuda_destroy(ctx);
        return nullptr;
    }
    ctx->layers.resize((size_t) cfg.n_layers);
    for (int64_t l = 0; l < cfg.n_layers; ++l) {
        const auto& src = model->layers()[(size_t) l];
        auto& dst = ctx->layers[(size_t) l];
        dst.kind = src.kind;
        bool ok = upload_tensor(src.attn_norm, dst.attn_norm, ctx->allocs, err);
        if (ok && src.kind == LayerKind::Mamba) {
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
                 upload_tensor(src.ffn_up_exps, dst.ffn_up_exps, ctx->allocs, err) &&
                 upload_tensor(src.ffn_down_exps, dst.ffn_down_exps, ctx->allocs, err) &&
                 upload_tensor(src.ffn_up_shexp, dst.ffn_up_shexp, ctx->allocs, err) &&
                 upload_tensor(src.ffn_down_shexp, dst.ffn_down_shexp, ctx->allocs, err);
        } else if (ok && src.kind == LayerKind::Attention) {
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

    const size_t conv_elems = (size_t) (cfg.n_mamba * cfg.ssm_conv_dim * std::max<int64_t>(0, cfg.ssm_conv_kernel - 1));
    const size_t ssm_elems = (size_t) (cfg.n_mamba * cfg.ssm_num_heads * cfg.ssm_head_dim * cfg.ssm_state_size);
    const size_t kv_elems = (size_t) (cfg.n_attn * max_ctx * cfg.n_head_kv * cfg.head_dim);
    ctx->conv_bytes = conv_elems * sizeof(float);
    ctx->ssm_bytes = ssm_elems * sizeof(float);
    int64_t max_ff_i64 = std::max({cfg.expert_ff, cfg.shared_ff, int64_t(1)});
    for (const auto& layer : model->layers()) {
        if (layer.kind == LayerKind::Moe) max_ff_i64 = std::max(max_ff_i64, layer.ffn_up_exps.ne1);
    }
    const size_t max_ff = (size_t) max_ff_i64;
    if (!alloc_f32(ctx->d_conv_state, std::max<size_t>(conv_elems, 1)) ||
        !alloc_f32(ctx->d_ssm_state, std::max<size_t>(ssm_elems, 1)) ||
        !alloc_f32(ctx->d_k_cache, std::max<size_t>(kv_elems, 1)) ||
        !alloc_f32(ctx->d_v_cache, std::max<size_t>(kv_elems, 1)) ||
        !alloc_f32(ctx->d_x, (size_t) cfg.n_embd) ||
        !alloc_f32(ctx->d_xn, (size_t) cfg.n_embd) ||
        !alloc_f32(ctx->d_mproj, (size_t) cfg.ssm_in_dim) ||
        !alloc_f32(ctx->d_mconv, (size_t) cfg.ssm_conv_dim) ||
        !alloc_f32(ctx->d_my, (size_t) cfg.ssm_inner_size) ||
        !alloc_f32(ctx->d_tmp, (size_t) cfg.n_embd) ||
        !alloc_f32(ctx->d_router, (size_t) std::max<int64_t>(cfg.n_expert, 1)) ||
        !alloc_f32(ctx->d_moe_up, max_ff) ||
        !alloc_f32(ctx->d_moe_down, (size_t) cfg.n_embd) ||
        !alloc_f32(ctx->d_q, (size_t) std::max<int64_t>(cfg.n_head * cfg.head_dim, 1)) ||
        !alloc_f32(ctx->d_k, (size_t) std::max<int64_t>(cfg.n_head_kv * cfg.head_dim, 1)) ||
        !alloc_f32(ctx->d_v, (size_t) std::max<int64_t>(cfg.n_head_kv * cfg.head_dim, 1)) ||
        !alloc_f32(ctx->d_ctx, (size_t) std::max<int64_t>(cfg.n_head * cfg.head_dim, 1)) ||
        !alloc_f32(ctx->d_logits, (size_t) cfg.n_vocab)) {
        cuda_destroy(ctx);
        return nullptr;
    }
    cuda_reset(ctx);
    return ctx;
}

void cuda_destroy(CudaContext* ctx) {
    if (!ctx) return;
    for (void* p : ctx->allocs) cudaFree(p);
    delete ctx;
}

void cuda_reset(CudaContext* ctx) {
    if (!ctx) return;
    if (ctx->conv_bytes) cudaMemset(ctx->d_conv_state, 0, ctx->conv_bytes);
    if (ctx->ssm_bytes) cudaMemset(ctx->d_ssm_state, 0, ctx->ssm_bytes);
}

bool cuda_forward_token(CudaContext* ctx, int32_t token_id, int64_t pos, bool compute_logits,
                        float* host_logits, std::string& err) {
    const auto& cfg = ctx->model->config();
    const int D = (int) cfg.n_embd;

    // Host embedding lookup -> H2D (tiny: 2688 floats = 10.7 KB)
    std::vector<float> h_emb((size_t) D);
    const auto& emb = ctx->model->token_embd();
    const int64_t row = std::clamp<int64_t>(token_id, 0, emb.ne1 - 1);
    if (emb.type == strata::quant::Type::F32) {
        std::memcpy(h_emb.data(), emb.row(row), (size_t) D * sizeof(float));
    } else if (emb.type == strata::quant::Type::F16) {
        const auto* h = reinterpret_cast<const uint16_t*>(emb.row(row));
        for (int i = 0; i < D; ++i) h_emb[(size_t) i] = strata::quant::fp16_to_fp32(h[i]);
    } else if (emb.type == strata::quant::Type::BF16) {
        const auto* b = reinterpret_cast<const uint16_t*>(emb.row(row));
        for (int i = 0; i < D; ++i) {
            uint32_t u = (uint32_t) b[i] << 16;
            std::memcpy(&h_emb[(size_t) i], &u, sizeof(float));
        }
    } else if (!strata::quant::dequant_row(emb.type, emb.row(row), h_emb.data(), D)) {
        err = "nemotron3 cuda: unsupported embedding tensor type";
        return false;
    }
    N3_CUDA_CHECK(cudaMemcpy(ctx->d_x, h_emb.data(), (size_t) D * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> h_router((size_t) std::max<int64_t>(cfg.n_expert, 1));
    for (int64_t l = 0; l < cfg.n_layers; ++l) {
        const auto& dl = ctx->layers[(size_t) l];
        const auto& hl = ctx->model->layers()[(size_t) l];
        k_rmsnorm<<<1, 256, 32 * sizeof(float)>>>(ctx->d_x, static_cast<const float*>(dl.attn_norm.ptr), ctx->d_xn, D, cfg.rms_eps);

        if (dl.kind == LayerKind::Mamba) {
            if (!launch_matvec(dl.ssm_in, ctx->d_xn, ctx->d_mproj, 0, err)) return false;
            const int slot = cfg.mamba_slot[(size_t) l];
            const size_t cst_off = (size_t) slot * (size_t) (cfg.ssm_conv_dim * (cfg.ssm_conv_kernel - 1));
            const size_t sst_off = (size_t) slot * (size_t) (cfg.ssm_num_heads * cfg.ssm_head_dim * cfg.ssm_state_size);
            const int conv_dim = (int) cfg.ssm_conv_dim;
            k_mamba_conv_silu<<<(conv_dim + 255) / 256, 256>>>(
                ctx->d_mproj + cfg.ssm_inner_size, ctx->d_conv_state + cst_off,
                static_cast<const float*>(dl.ssm_conv1d_w.ptr),
                static_cast<const float*>(dl.ssm_conv1d_b.ptr),
                ctx->d_mconv, conv_dim, (int) cfg.ssm_conv_kernel);
            k_mamba_ssm_step<<<(int) cfg.ssm_num_heads, (int) cfg.ssm_head_dim>>>(
                ctx->d_mconv, ctx->d_mconv + cfg.ssm_inner_size,
                ctx->d_mconv + cfg.ssm_inner_size + cfg.ssm_group_count * cfg.ssm_state_size,
                ctx->d_mproj + cfg.ssm_inner_size + cfg.ssm_conv_dim,
                static_cast<const float*>(dl.ssm_dt_bias.ptr),
                static_cast<const float*>(dl.ssm_a.ptr),
                static_cast<const float*>(dl.ssm_d.ptr),
                ctx->d_ssm_state + sst_off, ctx->d_my,
                (int) cfg.ssm_num_heads, (int) cfg.ssm_head_dim, (int) cfg.ssm_state_size, (int) cfg.ssm_group_count);
            k_mamba_gated_rmsnorm<<<(int) cfg.ssm_group_count, 256>>>(
                ctx->d_my, ctx->d_mproj, static_cast<const float*>(dl.ssm_norm.ptr),
                (int) cfg.ssm_group_count, (int) (cfg.ssm_inner_size / cfg.ssm_group_count), cfg.rms_eps);
            if (!launch_matvec(dl.ssm_out, ctx->d_my, ctx->d_tmp, 0, err)) return false;
            k_add_scaled<<<(D + 255) / 256, 256>>>(ctx->d_x, ctx->d_tmp, 1.0f, D);
        } else if (dl.kind == LayerKind::Moe) {
            if (!launch_matvec(dl.ffn_gate_inp, ctx->d_xn, ctx->d_router, 0, err)) return false;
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
                if (!launch_matvec(dl.ffn_up_exps, ctx->d_xn, ctx->d_moe_up, e, err)) return false;
                const int eff = (int) dl.ffn_up_exps.ne1;
                k_relu2<<<(eff + 255) / 256, 256>>>(ctx->d_moe_up, eff);
                if (!launch_matvec(dl.ffn_down_exps, ctx->d_moe_up, ctx->d_moe_down, e, err)) return false;
                k_add_scaled<<<(D + 255) / 256, 256>>>(ctx->d_x, ctx->d_moe_down, w, D);
            }
            if (dl.ffn_up_shexp.ptr && dl.ffn_down_shexp.ptr) {
                if (!launch_matvec(dl.ffn_up_shexp, ctx->d_xn, ctx->d_moe_up, 0, err)) return false;
                const int sff = (int) dl.ffn_up_shexp.ne1;
                k_relu2<<<(sff + 255) / 256, 256>>>(ctx->d_moe_up, sff);
                if (!launch_matvec(dl.ffn_down_shexp, ctx->d_moe_up, ctx->d_moe_down, 0, err)) return false;
                k_add_scaled<<<(D + 255) / 256, 256>>>(ctx->d_x, ctx->d_moe_down, 1.0f, D);
            }
        } else if (dl.kind == LayerKind::Attention) {
            if (!launch_matvec(dl.attn_q, ctx->d_xn, ctx->d_q, 0, err) ||
                !launch_matvec(dl.attn_k, ctx->d_xn, ctx->d_k, 0, err) ||
                !launch_matvec(dl.attn_v, ctx->d_xn, ctx->d_v, 0, err)) return false;
            const int slot = cfg.attn_slot[(size_t) l];
            const size_t kv_stride = (size_t) (cfg.n_head_kv * cfg.head_dim);
            const size_t loff = (size_t) slot * (size_t) ctx->max_ctx * kv_stride;
            const size_t poff = loff + (size_t) pos * kv_stride;
            N3_CUDA_CHECK(cudaMemcpy(ctx->d_k_cache + poff, ctx->d_k, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice));
            N3_CUDA_CHECK(cudaMemcpy(ctx->d_v_cache + poff, ctx->d_v, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice));
            k_nope_attn_step<<<(int) cfg.n_head, 128>>>(
                ctx->d_q, ctx->d_k_cache + loff, ctx->d_v_cache + loff,
                ctx->d_ctx, (int) pos, (int) cfg.n_head, (int) cfg.n_head_kv, (int) cfg.head_dim);
            N3_CUDA_CHECK(cudaGetLastError());
            if (!launch_matvec(dl.attn_output, ctx->d_ctx, ctx->d_tmp, 0, err)) return false;
            k_add_scaled<<<(D + 255) / 256, 256>>>(ctx->d_x, ctx->d_tmp, 1.0f, D);
        }
    }

    if (compute_logits && host_logits) {
        k_rmsnorm<<<1, 256, 32 * sizeof(float)>>>(ctx->d_x, static_cast<const float*>(ctx->output_norm.ptr), ctx->d_xn, D, cfg.rms_eps);
        if (!launch_matvec(ctx->output, ctx->d_xn, ctx->d_logits, 0, err)) return false;
        N3_CUDA_CHECK(cudaMemcpy(host_logits, ctx->d_logits, (size_t) cfg.n_vocab * sizeof(float), cudaMemcpyDeviceToHost));
    }
    return true;
}

}  // namespace strata::nemotron3
