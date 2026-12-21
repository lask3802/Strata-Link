// engine/src/nemotron3/nemotron3_engine.cpp - Nemotron Cascade 3 (nemotron_h_moe) CPU inference engine.
//
// Exact implementation of NVIDIA's NemotronHForCausalLM (modeling_nemotron_h.py):
//   - Pre-norm RMSNorm (eps = 1e-5) + residual per layer
//   - Mamba-2 SSD: ssm_in -> depthwise causal conv1d(k=4) + SiLU -> FP32 SSM recurrence ->
//     MambaRMSNormGated(group_size=512, norm_before_gate=false) -> ssm_out
//   - MoE: FP32 sigmoid router + e_score_correction_bias top-k selection (with optional group routing),
//     L1-normalized * routed_scaling_factor, ReLU^2 routed experts + ReLU^2 shared expert
//   - NoPE GQA Attention: causal SDPA without RoPE, FP16 or FP32 KV cache
//   - Quantized matvec/matmul via Strata's own strata_quant SIMD kernels (AVX2/FMA/F16C, AVX-512 VNNI, NEON)
#include "nemotron3_engine.hpp"
#include "nemotron3_remote.hpp"

#ifdef STRATA_NEMOTRON3_CUDA
#include "nemotron3_cuda.cuh"
#endif

#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/isa.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace strata::nemotron3 {

namespace {

inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

inline float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float softplus(float x) {
    return x > 20.0f ? x : std::log1p(std::exp(x));
}

inline float relu2(float x) {
    return x > 0.0f ? x * x : 0.0f;
}

void rmsnorm_f32(const float* x, const float* w, float* out, int64_t n, float eps) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double v = (double) x[i];
        ss += v * v;
    }
    const float inv = 1.0f / std::sqrt((float) (ss / (double) n) + eps);
    for (int64_t i = 0; i < n; ++i) {
        out[i] = x[i] * inv * w[i];
    }
}

void tensor_to_f32_row(const TensorView& tv, int64_t row, float* dst, int64_t slice = 0) {
    const uint8_t* src = tv.row(row, slice);
    const int64_t n = tv.ne0;
    using strata::quant::Type;
    if (tv.type == Type::F32) {
        std::memcpy(dst, src, (size_t) n * sizeof(float));
    } else if (tv.type == Type::F16) {
        const auto* h = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < n; ++i) dst[i] = strata::quant::fp16_to_fp32(h[i]);
    } else if (tv.type == Type::BF16) {
        const auto* b = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_fp32(b[i]);
    } else {
        strata::quant::dequant_row(tv.type, src, dst, n);
    }
}

void tensor_to_f32_flat(const TensorView& tv, std::vector<float>& dst) {
    const int64_t total = tv.ne0 * tv.ne1 * tv.ne2;
    dst.resize((size_t) total);
    for (int64_t s = 0; s < tv.ne2; ++s) {
        for (int64_t r = 0; r < tv.ne1; ++r) {
            tensor_to_f32_row(tv, r, dst.data() + ((s * tv.ne1 + r) * tv.ne0), s);
        }
    }
}

float dot_f32_f32(const float* a, const float* b, int64_t n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int64_t i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

float dot_f16_f32(const uint16_t* a, const float* b, int64_t n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int64_t i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += strata::quant::fp16_to_fp32(a[i + 0]) * b[i + 0];
        s1 += strata::quant::fp16_to_fp32(a[i + 1]) * b[i + 1];
        s2 += strata::quant::fp16_to_fp32(a[i + 2]) * b[i + 2];
        s3 += strata::quant::fp16_to_fp32(a[i + 3]) * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += strata::quant::fp16_to_fp32(a[i]) * b[i];
    return s;
}

float dot_bf16_f32(const uint16_t* a, const float* b, int64_t n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int64_t i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += bf16_to_fp32(a[i + 0]) * b[i + 0];
        s1 += bf16_to_fp32(a[i + 1]) * b[i + 1];
        s2 += bf16_to_fp32(a[i + 2]) * b[i + 2];
        s3 += bf16_to_fp32(a[i + 3]) * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += bf16_to_fp32(a[i]) * b[i];
    return s;
}

inline uint64_t xorshift64star(uint64_t& state) {
    if (state == 0) state = 0x9e3779b97f4a7c15ULL;
    uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

inline double uniform01(uint64_t& state) {
    return (double) (xorshift64star(state) >> 11) * (1.0 / 9007199254740992.0);
}

int default_cpu_threads() {
    const unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) return 4;
    // Prefer physical core count (~half of SMT threads) for memory-bandwidth-bound CPU MoE inference.
    const int n = hw >= 8 ? (int) (hw / 2) : (int) hw;
    return std::max(1, n);
}

}  // namespace

// ---------------------------------------------------------------------------
// ThreadPool
// ---------------------------------------------------------------------------
ThreadPool::ThreadPool(int n_threads) : n_threads_(std::max(1, n_threads)) {
    workers_.reserve((size_t) (n_threads_ - 1));
    for (int tid = 1; tid < n_threads_; ++tid) {
        workers_.emplace_back([this, tid]() {
            uint64_t seen_gen = 0;
            for (;;) {
                const std::function<void(int, int)>* fn = nullptr;
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_work_.wait(lk, [&]() { return stop_ || gen_ != seen_gen; });
                    if (stop_) return;
                    seen_gen = gen_;
                    fn = cur_fn_;
                }
                (*fn)(tid, n_threads_);
                if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(mu_);
                    cv_done_.notify_one();
                }
            }
        });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
}

void ThreadPool::parallel_for(const std::function<void(int, int)>& fn) {
    if (n_threads_ <= 1) {
        fn(0, 1);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        cur_fn_ = &fn;
        remaining_.store(n_threads_ - 1, std::memory_order_release);
        ++gen_;
    }
    cv_work_.notify_all();
    fn(0, n_threads_);
    if (remaining_.load(std::memory_order_acquire) != 0) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0; });
    }
}

// ---------------------------------------------------------------------------
// Nemotron3Engine lifecycle
// ---------------------------------------------------------------------------
Nemotron3Engine::~Nemotron3Engine() {
    if (remote_) {
        delete static_cast<RemoteStageClient*>(remote_);
        remote_ = nullptr;
    }
#ifdef STRATA_NEMOTRON3_CUDA
    if (cuda_ctx_) {
        cuda_destroy(static_cast<CudaContext*>(cuda_ctx_));
        cuda_ctx_ = nullptr;
    }
#endif
}

uint64_t Nemotron3Engine::model_hash() const {
    if (!model_) return 0;
    const auto& c = model_->config();
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
    mix((uint64_t) c.n_layers);
    mix((uint64_t) c.n_embd);
    mix((uint64_t) c.n_vocab);
    mix((uint64_t) c.n_expert);
    mix((uint64_t) c.n_expert_used);
    mix((uint64_t) c.ssm_num_heads);
    mix((uint64_t) c.ssm_state_size);
    mix((uint64_t) model_->total_weight_bytes());
    mix((uint64_t) (cuda_active_ ? KvDtype::FP32 : opt_.kv_dtype));
    mix((uint64_t) (cuda_active_ ? (opt_.cuda_fast ? 2 : 1) : 0));
    // Content fingerprint of all GGUF shards so same-shape weight revisions cannot silently mix (only called for split runs).
    const auto& shards = model_->shards();
    std::vector<uint64_t> words(524288);  // 4 MiB chunk for fast sequential hashing on 17+ GiB models
    for (size_t i = 0; i < shards.size(); ++i) {
        const auto& file = shards.shard(i);
        mix(file.file_size());
        for (uint64_t off = 0; off < file.file_size();) {
            const size_t n = std::min<uint64_t>(file.file_size() - off, words.size() * sizeof(uint64_t));
            words[(n - 1) / 8] = 0;
            if (!file.pread_at(off, words.data(), n)) return 0;
            for (size_t j = 0; j < (n + 7) / 8; ++j) mix(words[j]);
            off += n;
        }
    }
    return h;
}

std::string Nemotron3Engine::remote_peer_desc() const {
    if (!remote_) return "";
    return static_cast<const RemoteStageClient*>(remote_)->peer_desc();
}

bool Nemotron3Engine::init(const Nemotron3Model* model, const EngineOptions& opt, std::string& err) {
    if (!model) {
        err = "nemotron3: null model";
        return false;
    }
    model_ = model;
    opt_ = opt;
    const Nemotron3Config& cfg = model_->config();

    max_ctx_ = opt.max_context > 0 ? std::min(opt.max_context, cfg.max_context) : std::min<int64_t>(16384, cfg.max_context);
    if (max_ctx_ <= 0) {
        err = "nemotron3: invalid max_context";
        return false;
    }
    const int n_threads = opt.threads > 0 ? opt.threads : default_cpu_threads();
    pool_ = std::make_unique<ThreadPool>(n_threads);

    // Mamba-2 states (FP32)
    const int64_t conv_hist = std::max<int64_t>(0, cfg.ssm_conv_kernel - 1);
    conv_state_.assign((size_t) (cfg.n_mamba * cfg.ssm_conv_dim * conv_hist), 0.0f);
    ssm_state_.assign((size_t) (cfg.n_mamba * cfg.ssm_num_heads * cfg.ssm_head_dim * cfg.ssm_state_size), 0.0f);

    // Attention KV cache (only n_attn layers!)
    kv_stride_pos_ = cfg.n_head_kv * cfg.head_dim;
    kv_stride_layer_ = max_ctx_ * kv_stride_pos_;
    const size_t kv_elems = (size_t) (cfg.n_attn * kv_stride_layer_);
    k_cache_f16_.clear();
    v_cache_f16_.clear();
    k_cache_f32_.clear();
    v_cache_f32_.clear();
    if (opt_.kv_dtype == KvDtype::FP16) {
        k_cache_f16_.assign(kv_elems, 0);
        v_cache_f16_.assign(kv_elems, 0);
    } else {
        k_cache_f32_.assign(kv_elems, 0.0f);
        v_cache_f32_.assign(kv_elems, 0.0f);
    }

    // Single-token scratch
    const int64_t D = cfg.n_embd;
    int64_t max_ff = std::max({cfg.expert_ff, cfg.shared_ff, int64_t(1)});
    for (const auto& layer : model_->layers()) {
        if (layer.kind == LayerKind::Moe) max_ff = std::max(max_ff, layer.ffn_up_exps.ne1);
        else if (layer.kind == LayerKind::DenseMlp) max_ff = std::max(max_ff, layer.ffn_up.ne1);
    }
    const int64_t q_dim = cfg.n_head * cfg.head_dim;
    const int64_t kv_dim = cfg.n_head_kv * cfg.head_dim;

    x_cur_.resize((size_t) D);
    x_norm_.resize((size_t) D);
    mamba_proj_.resize((size_t) cfg.ssm_in_dim);
    mamba_conv_out_.resize((size_t) cfg.ssm_conv_dim);
    mamba_y_.resize((size_t) cfg.ssm_inner_size);
    mamba_out_.resize((size_t) D);
    moe_router_.resize((size_t) std::max<int64_t>(cfg.n_expert, 1));
    moe_up_.resize((size_t) max_ff);
    moe_down_.resize((size_t) D);
    moe_sh_up_.resize((size_t) std::max<int64_t>(cfg.shared_ff, 1));
    moe_acc_.resize((size_t) D);
    attn_q_.resize((size_t) std::max<int64_t>(q_dim, 1));
    attn_k_.resize((size_t) std::max<int64_t>(kv_dim, 1));
    attn_v_.resize((size_t) std::max<int64_t>(kv_dim, 1));
    attn_ctx_.resize((size_t) std::max<int64_t>(q_dim, 1));
    attn_out_.resize((size_t) D);
    logits_.resize((size_t) cfg.n_vocab);

    // Micro-batch scratch
    const int64_t B = std::max(1, opt_.prefill_batch);
    bx_cur_.resize((size_t) (B * D));
    bx_norm_.resize((size_t) (B * D));
    bmamba_proj_.resize((size_t) (B * cfg.ssm_in_dim));
    bmamba_y_.resize((size_t) (B * cfg.ssm_inner_size));
    bmamba_out_.resize((size_t) (B * D));
    bmoe_router_.resize((size_t) (B * std::max<int64_t>(cfg.n_expert, 1)));
    bmoe_up_.resize((size_t) (B * max_ff));
    bmoe_down_.resize((size_t) (B * D));
    bmoe_sh_up_.resize((size_t) (B * std::max<int64_t>(cfg.shared_ff, 1)));
    bmoe_sh_down_.resize((size_t) (B * D));
    battn_q_.resize((size_t) (B * std::max<int64_t>(q_dim, 1)));
    battn_k_.resize((size_t) (B * std::max<int64_t>(kv_dim, 1)));
    battn_v_.resize((size_t) (B * std::max<int64_t>(kv_dim, 1)));
    battn_ctx_.resize((size_t) (B * std::max<int64_t>(q_dim, 1)));
    battn_out_.resize((size_t) (B * D));

    layer_begin_ = opt_.layer_begin;
    layer_end_ = (opt_.layer_end < 0) ? cfg.n_layers : opt_.layer_end;
    load_head_ = opt_.load_head;
    if (layer_begin_ < 0 || layer_end_ > cfg.n_layers || layer_begin_ >= layer_end_) {
        err = "nemotron3: invalid layer range [" + std::to_string(layer_begin_) + ", " + std::to_string(layer_end_) + ")";
        return false;
    }
    if (!opt_.remote_stage.empty() && (layer_begin_ != 0 || layer_end_ >= cfg.n_layers)) {
        err = "nemotron3: --remote-stage requires 0 < --layer-split < " + std::to_string(cfg.n_layers);
        return false;
    }

    cuda_active_ = false;
    if (opt_.use_cuda) {
#ifdef STRATA_NEMOTRON3_CUDA
        cuda_ctx_ = cuda_create(model_, max_ctx_, opt_.cuda_device, layer_begin_, layer_end_, load_head_, opt_.cuda_fast, err);
        if (!cuda_ctx_) return false;
        cuda_active_ = true;
#else
        err = "nemotron3: --cuda requested, but strata-nemotron3 was built without NEMOTRON3_CUDA=ON";
        return false;
#endif
    }

    if (!opt_.remote_stage.empty()) {
        auto* rc = new RemoteStageClient();
        RemoteStageHello hello{};
        hello.n_layers = (int32_t) cfg.n_layers;
        hello.n_embd = (int32_t) cfg.n_embd;
        hello.n_vocab = (int32_t) cfg.n_vocab;
        hello.layer_begin = (int32_t) layer_begin_;
        hello.layer_end = (int32_t) layer_end_;
        hello.max_ctx = max_ctx_;
        hello.model_hash = model_hash();
        if (!rc->connect(opt_.remote_stage, hello, opt_.allow_plain_tcp, err)) {
            delete rc;
            return false;
        }
        remote_ = rc;
    }

    reset();
    return true;
}

void Nemotron3Engine::reset() {
    pos_ = 0;
    history_.clear();
    std::fill(conv_state_.begin(), conv_state_.end(), 0.0f);
    std::fill(ssm_state_.begin(), ssm_state_.end(), 0.0f);
#ifdef STRATA_NEMOTRON3_CUDA
    if (cuda_active_ && cuda_ctx_) {
        cuda_reset(static_cast<CudaContext*>(cuda_ctx_));
    }
#endif
    if (remote_) {
        std::string rerr;
        (void) static_cast<RemoteStageClient*>(remote_)->reset(rerr);
    }
}

SessionSnapshot Nemotron3Engine::snapshot() const {
    SessionSnapshot s;
    s.pos = pos_;
    s.tokens = history_;
#ifdef STRATA_NEMOTRON3_CUDA
    if (cuda_active_ && cuda_ctx_) {
        if (!cuda_snapshot(static_cast<const CudaContext*>(cuda_ctx_), s.conv_state, s.ssm_state)) {
            s.pos = -1;
            return s;
        }
    } else
#endif
    {
        s.conv_state = conv_state_;
        s.ssm_state = ssm_state_;
    }
    if (remote_) {
        const uint64_t cid = next_remote_ckpt_id_++;
        std::string rerr;
        if (static_cast<RemoteStageClient*>(remote_)->save_ckpt(cid, rerr)) {
            s.remote_ckpt_id = cid;
        }
    }
    return s;
}

bool Nemotron3Engine::restore(const SessionSnapshot& snap) {
    if (snap.pos < 0 || snap.pos > max_ctx_) return false;
    if (remote_) {
        if (snap.remote_ckpt_id == 0) return false;
        std::string rerr;
        if (!static_cast<RemoteStageClient*>(remote_)->restore_ckpt(snap.remote_ckpt_id, rerr)) return false;
    }
#ifdef STRATA_NEMOTRON3_CUDA
    if (cuda_active_ && cuda_ctx_) {
        if (!cuda_restore(static_cast<CudaContext*>(cuda_ctx_), snap.conv_state, snap.ssm_state)) return false;
        pos_ = snap.pos;
        history_ = snap.tokens;
        return true;
    }
#endif
    if (snap.conv_state.size() != conv_state_.size() || snap.ssm_state.size() != ssm_state_.size()) return false;
    pos_ = snap.pos;
    history_ = snap.tokens;
    conv_state_ = snap.conv_state;
    ssm_state_ = snap.ssm_state;
    return true;
}

// ---------------------------------------------------------------------------
// Quantized matvec & matmul using strata_quant
// ---------------------------------------------------------------------------
void Nemotron3Engine::quantize_act(strata::quant::Type wtype, const float* x, int64_t n, std::vector<uint8_t>& buf) {
    const auto* ti = strata::quant::type_info(wtype);
    if (!ti || ti->act == strata::quant::Type::F32) return;
    const size_t bytes = strata::quant::row_bytes((int) ti->act, n);
    if (buf.size() < bytes) buf.resize(bytes);
    const auto arith = strata::quant::default_arith();
    const auto* ak = strata::quant::act_kernel(ti->act, arith);
    if (ak && ak->fn) {
        ak->fn(x, buf.data(), n);
    } else if (ti->act == strata::quant::Type::Q8_0) {
        strata::quant::quantize_q8_0_ref(x, buf.data(), n);
    } else if (ti->act == strata::quant::Type::Q8_1) {
        strata::quant::quantize_q8_1_ref(x, buf.data(), n);
    } else if (ti->act == strata::quant::Type::Q8_K) {
        strata::quant::quantize_q8_K_ref(x, buf.data(), n);
    }
}

void Nemotron3Engine::matvec(const TensorView& w, const float* x, float* out, int64_t slice) {
    const int64_t K = w.ne0;
    const int64_t M = w.ne1;
    const uint8_t* wbase = w.expert_slice(slice);
    const size_t rb = w.row_bytes;
    using strata::quant::Type;

    if (w.type == Type::F32) {
        pool_->parallel_for([&](int tid, int nt) {
            const int64_t r0 = (M * tid) / nt;
            const int64_t r1 = (M * (tid + 1)) / nt;
            for (int64_t r = r0; r < r1; ++r) {
                out[r] = dot_f32_f32(reinterpret_cast<const float*>(wbase + (size_t) r * rb), x, K);
            }
        });
        return;
    }
    if (w.type == Type::F16) {
        pool_->parallel_for([&](int tid, int nt) {
            const int64_t r0 = (M * tid) / nt;
            const int64_t r1 = (M * (tid + 1)) / nt;
            for (int64_t r = r0; r < r1; ++r) {
                out[r] = dot_f16_f32(reinterpret_cast<const uint16_t*>(wbase + (size_t) r * rb), x, K);
            }
        });
        return;
    }
    if (w.type == Type::BF16) {
        pool_->parallel_for([&](int tid, int nt) {
            const int64_t r0 = (M * tid) / nt;
            const int64_t r1 = (M * (tid + 1)) / nt;
            for (int64_t r = r0; r < r1; ++r) {
                out[r] = dot_bf16_f32(reinterpret_cast<const uint16_t*>(wbase + (size_t) r * rb), x, K);
            }
        });
        return;
    }

    const auto arith = strata::quant::default_arith();
    const auto* dk = strata::quant::dot_kernel(w.type, arith);
    const auto* dk4 = strata::quant::dot_x4_kernel(w.type, arith);
    if (dk && dk->fn) {
        quantize_act(w.type, x, K, act_buf_);
        const void* act = act_buf_.data();
        const int ki = (int) K;
        pool_->parallel_for([&](int tid, int nt) {
            const int64_t r0 = (M * tid) / nt;
            const int64_t r1 = (M * (tid + 1)) / nt;
            int64_t r = r0;
            if (dk4 && dk4->fn) {
                for (; r + 3 < r1; r += 4) {
                    dk4->fn(ki, out + r, wbase + (size_t) r * rb, rb, act);
                }
            }
            for (; r < r1; ++r) {
                dk->fn(ki, out + r, wbase + (size_t) r * rb, act);
            }
        });
        return;
    }

    // Fallback: scalar dequant + F32 dot
    pool_->parallel_for([&](int tid, int nt) {
        std::vector<float> tmp((size_t) K);
        const int64_t r0 = (M * tid) / nt;
        const int64_t r1 = (M * (tid + 1)) / nt;
        for (int64_t r = r0; r < r1; ++r) {
            strata::quant::dequant_row(w.type, wbase + (size_t) r * rb, tmp.data(), K);
            out[r] = dot_f32_f32(tmp.data(), x, K);
        }
    });
}

void Nemotron3Engine::matmul(const TensorView& w, const float* X, int64_t B, float* Y, int64_t slice) {
    if (B == 1) {
        matvec(w, X, Y, slice);
        return;
    }
    const int64_t K = w.ne0;
    const int64_t M = w.ne1;
    const uint8_t* wbase = w.expert_slice(slice);
    const size_t rb = w.row_bytes;
    using strata::quant::Type;

    if (w.type == Type::F32 || w.type == Type::F16 || w.type == Type::BF16) {
        pool_->parallel_for([&](int tid, int nt) {
            const int64_t r0 = (M * tid) / nt;
            const int64_t r1 = (M * (tid + 1)) / nt;
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t* wrow = wbase + (size_t) r * rb;
                for (int64_t b = 0; b < B; ++b) {
                    const float* xb = X + b * K;
                    float v = 0.0f;
                    if (w.type == Type::F32) v = dot_f32_f32(reinterpret_cast<const float*>(wrow), xb, K);
                    else if (w.type == Type::F16) v = dot_f16_f32(reinterpret_cast<const uint16_t*>(wrow), xb, K);
                    else v = dot_bf16_f32(reinterpret_cast<const uint16_t*>(wrow), xb, K);
                    Y[b * M + r] = v;
                }
            }
        });
        return;
    }

    const auto arith = strata::quant::default_arith();
    const auto* dk = strata::quant::dot_kernel(w.type, arith);
    const auto* dk4 = strata::quant::dot_x4_kernel(w.type, arith);
    const auto* ti = strata::quant::type_info(w.type);
    if (dk && dk->fn && ti) {
        const size_t act_row_bytes = strata::quant::row_bytes((int) ti->act, K);
        if (act_batch_buf_.size() < (size_t) B * act_row_bytes) {
            act_batch_buf_.resize((size_t) B * act_row_bytes);
        }
        const auto* ak = strata::quant::act_kernel(ti->act, arith);
        for (int64_t b = 0; b < B; ++b) {
            uint8_t* dst = act_batch_buf_.data() + (size_t) b * act_row_bytes;
            const float* xb = X + b * K;
            if (ak && ak->fn) ak->fn(xb, dst, K);
            else if (ti->act == Type::Q8_0) strata::quant::quantize_q8_0_ref(xb, dst, K);
            else if (ti->act == Type::Q8_1) strata::quant::quantize_q8_1_ref(xb, dst, K);
            else if (ti->act == Type::Q8_K) strata::quant::quantize_q8_K_ref(xb, dst, K);
        }
        const int ki = (int) K;
        pool_->parallel_for([&](int tid, int nt) {
            const int64_t r0 = (M * tid) / nt;
            const int64_t r1 = (M * (tid + 1)) / nt;
            int64_t r = r0;
            if (dk4 && dk4->fn) {
                for (; r + 3 < r1; r += 4) {
                    const uint8_t* wb = wbase + (size_t) r * rb;
                    for (int64_t b = 0; b < B; ++b) {
                        float tmp4[4];
                        dk4->fn(ki, tmp4, wb, rb, act_batch_buf_.data() + (size_t) b * act_row_bytes);
                        float* yb = Y + b * M + r;
                        yb[0] = tmp4[0];
                        yb[1] = tmp4[1];
                        yb[2] = tmp4[2];
                        yb[3] = tmp4[3];
                    }
                }
            }
            for (; r < r1; ++r) {
                const uint8_t* wrow = wbase + (size_t) r * rb;
                for (int64_t b = 0; b < B; ++b) {
                    dk->fn(ki, &Y[b * M + r], wrow, act_batch_buf_.data() + (size_t) b * act_row_bytes);
                }
            }
        });
        return;
    }

    pool_->parallel_for([&](int tid, int nt) {
        std::vector<float> tmp((size_t) K);
        const int64_t r0 = (M * tid) / nt;
        const int64_t r1 = (M * (tid + 1)) / nt;
        for (int64_t r = r0; r < r1; ++r) {
            strata::quant::dequant_row(w.type, wbase + (size_t) r * rb, tmp.data(), K);
            for (int64_t b = 0; b < B; ++b) {
                Y[b * M + r] = dot_f32_f32(tmp.data(), X + b * K, K);
            }
        }
    });
}

void Nemotron3Engine::embed_lookup(int32_t token_id, float* out) {
    const auto& emb = model_->token_embd();
    const int64_t id = std::clamp<int64_t>(token_id, 0, emb.ne1 - 1);
    tensor_to_f32_row(emb, id, out);
}

// ---------------------------------------------------------------------------
// Mamba-2 SSD block
// ---------------------------------------------------------------------------
void Nemotron3Engine::run_mamba_step(int64_t layer, const float* x_norm, float* residual) {
    const Nemotron3Config& cfg = model_->config();
    const LayerWeights& lw = model_->layers()[(size_t) layer];
    const int32_t slot = cfg.mamba_slot[(size_t) layer];

    const int64_t D = cfg.n_embd;
    const int64_t d_inner = cfg.ssm_inner_size;
    const int64_t conv_dim = cfg.ssm_conv_dim;
    const int64_t conv_k = cfg.ssm_conv_kernel;
    const int64_t conv_hist = std::max<int64_t>(0, conv_k - 1);
    const int64_t n_heads = cfg.ssm_num_heads;
    const int64_t head_dim = cfg.ssm_head_dim;
    const int64_t d_state = cfg.ssm_state_size;
    const int64_t n_groups = cfg.ssm_group_count;
    const int64_t heads_per_group = n_heads / n_groups;
    const int64_t group_size = d_inner / n_groups;

    // 1. in_proj: [z(d_inner), xBC(conv_dim), dt(n_heads)]
    matvec(lw.ssm_in, x_norm, mamba_proj_.data());

    const float* z = mamba_proj_.data();
    const float* xBC_in = mamba_proj_.data() + d_inner;
    const float* dt_in = mamba_proj_.data() + d_inner + conv_dim;

    // 2. Depthwise causal conv1d + SiLU (parallel across conv_dim channels)
    float* conv_st_base = conv_state_.data() + (size_t) slot * (size_t) (conv_dim * conv_hist);
    const float* conv_w = reinterpret_cast<const float*>(lw.ssm_conv1d_w.data);
    const float* conv_b = lw.ssm_conv1d_b.valid() ? reinterpret_cast<const float*>(lw.ssm_conv1d_b.data) : nullptr;

    pool_->parallel_for([&](int tid, int nt) {
        const int64_t c0 = (conv_dim * tid) / nt;
        const int64_t c1 = (conv_dim * (tid + 1)) / nt;
        for (int64_t c = c0; c < c1; ++c) {
            float* st = conv_st_base + c * conv_hist;
            const float* w = conv_w + c * conv_k;
            float acc = conv_b ? conv_b[c] : 0.0f;
            for (int64_t k = 0; k < conv_hist; ++k) {
                acc += st[k] * w[k];
            }
            const float cur = xBC_in[c];
            acc += cur * w[conv_k - 1];
            for (int64_t k = 0; k + 1 < conv_hist; ++k) {
                st[k] = st[k + 1];
            }
            if (conv_hist > 0) st[conv_hist - 1] = cur;
            mamba_conv_out_[(size_t) c] = silu(acc);
        }
    });

    // 3. Selective SSM recurrence (parallel across n_heads)
    const float* x_act = mamba_conv_out_.data();
    const float* B_act = mamba_conv_out_.data() + d_inner;
    const float* C_act = mamba_conv_out_.data() + d_inner + n_groups * d_state;
    const float* dt_bias = reinterpret_cast<const float*>(lw.ssm_dt_bias.data);
    const float* A_vec = reinterpret_cast<const float*>(lw.ssm_a.data);  // already -exp(A_log)
    const float* D_vec = reinterpret_cast<const float*>(lw.ssm_d.data);
    float* ssm_base = ssm_state_.data() + (size_t) slot * (size_t) (n_heads * head_dim * d_state);

    pool_->parallel_for([&](int tid, int nt) {
        const int64_t h0 = (n_heads * tid) / nt;
        const int64_t h1 = (n_heads * (tid + 1)) / nt;
        for (int64_t h = h0; h < h1; ++h) {
            const float dt = softplus(dt_in[h] + dt_bias[h]);
            const float dA = std::exp(dt * A_vec[h]);
            const float Dh = D_vec[h];
            const int64_t g = h / heads_per_group;
            const float* Bg = B_act + g * d_state;
            const float* Cg = C_act + g * d_state;
            const float* xh = x_act + h * head_dim;
            float* yh = mamba_y_.data() + h * head_dim;
            float* Sh = ssm_base + h * (head_dim * d_state);

            for (int64_t d = 0; d < head_dim; ++d) {
                const float xval = xh[d];
                const float dt_x = dt * xval;
                float* Srow = Sh + d * d_state;
                float yacc = 0.0f;
                for (int64_t n = 0; n < d_state; ++n) {
                    const float s = Srow[n] * dA + dt_x * Bg[n];
                    Srow[n] = s;
                    yacc += s * Cg[n];
                }
                yh[d] = yacc + Dh * xval;
            }
        }
    });

    // 4. MambaRMSNormGated(group_size=512, norm_before_gate=false):
    //    FIRST y = y * silu(z), THEN group-wise RMSNorm * ssm_norm_weight.
    const float* norm_w = reinterpret_cast<const float*>(lw.ssm_norm.data);
    for (int64_t g = 0; g < n_groups; ++g) {
        const int64_t off = g * group_size;
        double ss = 0.0;
        for (int64_t i = 0; i < group_size; ++i) {
            const float gated = mamba_y_[(size_t) (off + i)] * silu(z[off + i]);
            mamba_y_[(size_t) (off + i)] = gated;
            ss += (double) gated * (double) gated;
        }
        const float inv = 1.0f / std::sqrt((float) (ss / (double) group_size) + cfg.rms_eps);
        for (int64_t i = 0; i < group_size; ++i) {
            mamba_y_[(size_t) (off + i)] = mamba_y_[(size_t) (off + i)] * inv * norm_w[off + i];
        }
    }

    // 5. out_proj + residual add
    matvec(lw.ssm_out, mamba_y_.data(), mamba_out_.data());
    for (int64_t i = 0; i < D; ++i) residual[i] += mamba_out_[(size_t) i];
}

void Nemotron3Engine::run_mamba_batch(int64_t layer, const float* X_norm, int64_t B, float* R) {
    const Nemotron3Config& cfg = model_->config();
    const LayerWeights& lw = model_->layers()[(size_t) layer];
    const int32_t slot = cfg.mamba_slot[(size_t) layer];

    const int64_t D = cfg.n_embd;
    const int64_t d_inner = cfg.ssm_inner_size;
    const int64_t conv_dim = cfg.ssm_conv_dim;
    const int64_t conv_k = cfg.ssm_conv_kernel;
    const int64_t conv_hist = std::max<int64_t>(0, conv_k - 1);
    const int64_t n_heads = cfg.ssm_num_heads;
    const int64_t head_dim = cfg.ssm_head_dim;
    const int64_t d_state = cfg.ssm_state_size;
    const int64_t n_groups = cfg.ssm_group_count;
    const int64_t heads_per_group = n_heads / n_groups;
    const int64_t group_size = d_inner / n_groups;

    // 1. Batched in_proj (streams ssm_in weights once for all B tokens!)
    matmul(lw.ssm_in, X_norm, B, bmamba_proj_.data());

    float* conv_st_base = conv_state_.data() + (size_t) slot * (size_t) (conv_dim * conv_hist);
    const float* conv_w = reinterpret_cast<const float*>(lw.ssm_conv1d_w.data);
    const float* conv_b = lw.ssm_conv1d_b.valid() ? reinterpret_cast<const float*>(lw.ssm_conv1d_b.data) : nullptr;
    const float* dt_bias = reinterpret_cast<const float*>(lw.ssm_dt_bias.data);
    const float* A_vec = reinterpret_cast<const float*>(lw.ssm_a.data);
    const float* D_vec = reinterpret_cast<const float*>(lw.ssm_d.data);
    const float* norm_w = reinterpret_cast<const float*>(lw.ssm_norm.data);
    float* ssm_base = ssm_state_.data() + (size_t) slot * (size_t) (n_heads * head_dim * d_state);

    // 2. Depthwise causal conv1d + SiLU over all B steps in-place on bmamba_proj_'s xBC slice (parallel over channels!)
    pool_->parallel_for([&](int tid, int nt) {
        const int64_t c0 = (conv_dim * tid) / nt;
        const int64_t c1 = (conv_dim * (tid + 1)) / nt;
        for (int64_t c = c0; c < c1; ++c) {
            float* st = conv_st_base + c * conv_hist;
            const float* w = conv_w + c * conv_k;
            const float bias = conv_b ? conv_b[c] : 0.0f;
            for (int64_t b = 0; b < B; ++b) {
                float& cur_ref = bmamba_proj_[(size_t) (b * cfg.ssm_in_dim + d_inner + c)];
                const float cur = cur_ref;
                float acc = bias;
                for (int64_t k = 0; k < conv_hist; ++k) acc += st[k] * w[k];
                acc += cur * w[conv_k - 1];
                for (int64_t k = 0; k + 1 < conv_hist; ++k) st[k] = st[k + 1];
                if (conv_hist > 0) st[conv_hist - 1] = cur;
                cur_ref = silu(acc);
            }
        }
    });

    // 3. SSM recurrence over all B steps (parallel across n_heads — each head holds its state hot in L1/L2!)
    pool_->parallel_for([&](int tid, int nt) {
        const int64_t h0 = (n_heads * tid) / nt;
        const int64_t h1 = (n_heads * (tid + 1)) / nt;
        for (int64_t h = h0; h < h1; ++h) {
            const float Ah = A_vec[h];
            const float Dh = D_vec[h];
            const float dtb = dt_bias[h];
            const int64_t g = h / heads_per_group;
            float* Sh = ssm_base + h * (head_dim * d_state);
            for (int64_t b = 0; b < B; ++b) {
                const float* row = bmamba_proj_.data() + b * cfg.ssm_in_dim;
                const float* xh = row + d_inner + h * head_dim;
                const float* Bg = row + d_inner + d_inner + g * d_state;
                const float* Cg = row + d_inner + d_inner + n_groups * d_state + g * d_state;
                const float dt = softplus(row[d_inner + conv_dim + h] + dtb);
                const float dA = std::exp(dt * Ah);
                float* yh = bmamba_y_.data() + b * d_inner + h * head_dim;

                for (int64_t d = 0; d < head_dim; ++d) {
                    const float xval = xh[d];
                    const float dt_x = dt * xval;
                    float* Srow = Sh + d * d_state;
                    float yacc = 0.0f;
                    for (int64_t n = 0; n < d_state; ++n) {
                        const float s = Srow[n] * dA + dt_x * Bg[n];
                        Srow[n] = s;
                        yacc += s * Cg[n];
                    }
                    yh[d] = yacc + Dh * xval;
                }
            }
        }
    });

    // 4. MambaRMSNormGated per token & group
    for (int64_t b = 0; b < B; ++b) {
        const float* zb = bmamba_proj_.data() + b * cfg.ssm_in_dim;
        float* yb = bmamba_y_.data() + b * d_inner;
        for (int64_t g = 0; g < n_groups; ++g) {
            const int64_t off = g * group_size;
            double ss = 0.0;
            for (int64_t i = 0; i < group_size; ++i) {
                const float gated = yb[off + i] * silu(zb[off + i]);
                yb[off + i] = gated;
                ss += (double) gated * (double) gated;
            }
            const float inv = 1.0f / std::sqrt((float) (ss / (double) group_size) + cfg.rms_eps);
            for (int64_t i = 0; i < group_size; ++i) {
                yb[off + i] = yb[off + i] * inv * norm_w[off + i];
            }
        }
    }

    // 5. Batched out_proj + residual add
    matmul(lw.ssm_out, bmamba_y_.data(), B, bmamba_out_.data());
    for (int64_t i = 0; i < B * D; ++i) R[i] += bmamba_out_[(size_t) i];
}

// ---------------------------------------------------------------------------
// MoE block (FP32 sigmoid router + bias + top-k + ReLU^2 routed & shared)
// ---------------------------------------------------------------------------
namespace {

void select_topk_experts(const float* router_logits, const float* bias, const Nemotron3Config& cfg,
                         int32_t* out_idx, float* out_w) {
    const int64_t E = cfg.n_expert;
    const int64_t K = cfg.n_expert_used;
    std::vector<float> scores((size_t) E);
    std::vector<float> choice((size_t) E);
    for (int64_t e = 0; e < E; ++e) {
        const float s = 1.0f / (1.0f + std::exp(-router_logits[e]));
        scores[(size_t) e] = s;
        choice[(size_t) e] = s + (bias ? bias[e] : 0.0f);
    }

    // Optional group-limited routing (NemotronHTopkRouter.get_topk_indices)
    if (cfg.n_expert_group > 1 && cfg.n_expert_group_used < cfg.n_expert_group &&
        E % cfg.n_expert_group == 0) {
        const int64_t G = cfg.n_expert_group;
        const int64_t EG = E / G;
        std::vector<std::pair<float, int64_t>> gscores((size_t) G);
        for (int64_t g = 0; g < G; ++g) {
            float m1 = -std::numeric_limits<float>::infinity();
            float m2 = -std::numeric_limits<float>::infinity();
            for (int64_t j = 0; j < EG; ++j) {
                const float v = choice[(size_t) (g * EG + j)];
                if (v > m1) { m2 = m1; m1 = v; }
                else if (v > m2) { m2 = v; }
            }
            gscores[(size_t) g] = {m1 + (EG >= 2 ? m2 : 0.0f), g};
        }
        std::partial_sort(gscores.begin(), gscores.begin() + cfg.n_expert_group_used, gscores.end(),
                          [](const auto& a, const auto& b) {
                              return a.first > b.first || (a.first == b.first && a.second < b.second);
                          });
        std::vector<uint8_t> keep((size_t) G, 0);
        for (int64_t i = 0; i < cfg.n_expert_group_used; ++i) keep[(size_t) gscores[(size_t) i].second] = 1;
        for (int64_t g = 0; g < G; ++g) {
            if (!keep[(size_t) g]) {
                for (int64_t j = 0; j < EG; ++j) choice[(size_t) (g * EG + j)] = 0.0f;
            }
        }
    }

    std::vector<int32_t> order((size_t) E);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int32_t a, int32_t b) {
        const float ca = choice[(size_t) a];
        const float cb = choice[(size_t) b];
        return ca > cb || (ca == cb && a < b);
    });

    float sum_w = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
        out_idx[k] = order[(size_t) k];
        out_w[k] = scores[(size_t) out_idx[k]];
        sum_w += out_w[k];
    }
    if (cfg.expert_weights_norm) {
        const float denom = sum_w + 1e-20f;
        for (int64_t k = 0; k < K; ++k) out_w[k] /= denom;
    }
    for (int64_t k = 0; k < K; ++k) out_w[k] *= cfg.expert_weights_scale;
}

}  // namespace

void Nemotron3Engine::run_moe_step(int64_t layer, const float* x_norm, float* residual) {
    const Nemotron3Config& cfg = model_->config();
    const LayerWeights& lw = model_->layers()[(size_t) layer];
    const int64_t D = cfg.n_embd;
    const int64_t K = cfg.n_expert_used;
    const int64_t eff = lw.ffn_up_exps.ne1;

    // 1. Router logits (always FP32)
    matvec(lw.ffn_gate_inp, x_norm, moe_router_.data());
    const float* bias = lw.exp_probs_b.valid() ? reinterpret_cast<const float*>(lw.exp_probs_b.data) : nullptr;
    std::vector<int32_t> top_idx((size_t) K);
    std::vector<float> top_w((size_t) K);
    select_topk_experts(moe_router_.data(), bias, cfg, top_idx.data(), top_w.data());

    std::fill(moe_acc_.begin(), moe_acc_.end(), 0.0f);

    // 2. Routed experts (ReLU^2: down(relu2(up(x)))) — original accumulation order preserved for default single-node parity.
    for (int64_t k = 0; k < K; ++k) {
        const int32_t e = top_idx[(size_t) k];
        const float w = top_w[(size_t) k];
        matvec(lw.ffn_up_exps, x_norm, moe_up_.data(), e);
        for (int64_t i = 0; i < eff; ++i) moe_up_[(size_t) i] = relu2(moe_up_[(size_t) i]);
        matvec(lw.ffn_down_exps, moe_up_.data(), moe_down_.data(), e);
        for (int64_t i = 0; i < D; ++i) moe_acc_[(size_t) i] += w * moe_down_[(size_t) i];
    }

    // 3. Shared expert (ReLU^2: down_shexp(relu2(up_shexp(x))))
    if (lw.ffn_up_shexp.valid() && lw.ffn_down_shexp.valid()) {
        const int64_t sff = lw.ffn_up_shexp.ne1;
        matvec(lw.ffn_up_shexp, x_norm, moe_sh_up_.data());
        for (int64_t i = 0; i < sff; ++i) moe_sh_up_[(size_t) i] = relu2(moe_sh_up_[(size_t) i]);
        matvec(lw.ffn_down_shexp, moe_sh_up_.data(), moe_down_.data());
        for (int64_t i = 0; i < D; ++i) moe_acc_[(size_t) i] += moe_down_[(size_t) i];
    }

    for (int64_t i = 0; i < D; ++i) residual[i] += moe_acc_[(size_t) i];
}

void Nemotron3Engine::run_moe_batch(int64_t layer, const float* X_norm, int64_t B, float* R) {
    const Nemotron3Config& cfg = model_->config();
    const LayerWeights& lw = model_->layers()[(size_t) layer];
    const int64_t D = cfg.n_embd;
    const int64_t E = cfg.n_expert;
    const int64_t K = cfg.n_expert_used;
    const int64_t eff = lw.ffn_up_exps.ne1;

    // 1. Batched router logits
    matmul(lw.ffn_gate_inp, X_norm, B, bmoe_router_.data());
    const float* bias = lw.exp_probs_b.valid() ? reinterpret_cast<const float*>(lw.exp_probs_b.data) : nullptr;

    // Group (token_idx, weight) by expert so each active expert matrix is streamed ONCE per micro-batch!
    std::vector<std::vector<std::pair<int64_t, float>>> buckets((size_t) E);
    std::vector<int32_t> top_idx((size_t) K);
    std::vector<float> top_w((size_t) K);
    for (int64_t b = 0; b < B; ++b) {
        select_topk_experts(bmoe_router_.data() + b * E, bias, cfg, top_idx.data(), top_w.data());
        for (int64_t k = 0; k < K; ++k) {
            buckets[(size_t) top_idx[(size_t) k]].emplace_back(b, top_w[(size_t) k]);
        }
    }

    // 2. Shared expert (batched)
    if (lw.ffn_up_shexp.valid() && lw.ffn_down_shexp.valid()) {
        const int64_t sff = lw.ffn_up_shexp.ne1;
        matmul(lw.ffn_up_shexp, X_norm, B, bmoe_sh_up_.data());
        for (int64_t i = 0; i < B * sff; ++i) bmoe_sh_up_[(size_t) i] = relu2(bmoe_sh_up_[(size_t) i]);
        matmul(lw.ffn_down_shexp, bmoe_sh_up_.data(), B, bmoe_sh_down_.data());
        for (int64_t i = 0; i < B * D; ++i) R[i] += bmoe_sh_down_[(size_t) i];
    }

    // 3. Routed experts grouped by expert ID
    std::vector<float> ex_in((size_t) (B * D));
    for (int64_t e = 0; e < E; ++e) {
        const auto& grp = buckets[(size_t) e];
        if (grp.empty()) continue;
        const int64_t nb = (int64_t) grp.size();
        for (int64_t j = 0; j < nb; ++j) {
            std::memcpy(ex_in.data() + j * D, X_norm + grp[(size_t) j].first * D, (size_t) D * sizeof(float));
        }
        matmul(lw.ffn_up_exps, ex_in.data(), nb, bmoe_up_.data(), e);
        for (int64_t i = 0; i < nb * eff; ++i) bmoe_up_[(size_t) i] = relu2(bmoe_up_[(size_t) i]);
        matmul(lw.ffn_down_exps, bmoe_up_.data(), nb, bmoe_down_.data(), e);
        for (int64_t j = 0; j < nb; ++j) {
            const int64_t b = grp[(size_t) j].first;
            const float w = grp[(size_t) j].second;
            float* rb = R + b * D;
            const float* db = bmoe_down_.data() + j * D;
            for (int64_t i = 0; i < D; ++i) rb[i] += w * db[i];
        }
    }
}

void Nemotron3Engine::run_dense_mlp_step(int64_t layer, const float* x_norm, float* residual) {
    const Nemotron3Config& cfg = model_->config();
    const LayerWeights& lw = model_->layers()[(size_t) layer];
    const int64_t D = cfg.n_embd;
    const int64_t ff = lw.ffn_up.ne1;
    if ((int64_t) moe_up_.size() < ff) moe_up_.resize((size_t) ff);
    matvec(lw.ffn_up, x_norm, moe_up_.data());
    for (int64_t i = 0; i < ff; ++i) moe_up_[(size_t) i] = relu2(moe_up_[(size_t) i]);
    matvec(lw.ffn_down, moe_up_.data(), moe_down_.data());
    for (int64_t i = 0; i < D; ++i) residual[i] += moe_down_[(size_t) i];
}

// ---------------------------------------------------------------------------
// Attention block (NoPE GQA, causal SDPA with online softmax)
// ---------------------------------------------------------------------------
void Nemotron3Engine::kv_store(int32_t attn_slot, int64_t token_pos, const float* k, const float* v) {
    const size_t base = (size_t) attn_slot * (size_t) kv_stride_layer_ + (size_t) token_pos * (size_t) kv_stride_pos_;
    if (opt_.kv_dtype == KvDtype::FP16) {
        uint16_t* kd = k_cache_f16_.data() + base;
        uint16_t* vd = v_cache_f16_.data() + base;
        for (int64_t i = 0; i < kv_stride_pos_; ++i) {
            kd[i] = strata::quant::fp32_to_fp16(k[i]);
            vd[i] = strata::quant::fp32_to_fp16(v[i]);
        }
    } else {
        std::memcpy(k_cache_f32_.data() + base, k, (size_t) kv_stride_pos_ * sizeof(float));
        std::memcpy(v_cache_f32_.data() + base, v, (size_t) kv_stride_pos_ * sizeof(float));
    }
}

void Nemotron3Engine::run_attn_step(int64_t layer, const float* x_norm, int64_t token_pos, float* residual) {
    const Nemotron3Config& cfg = model_->config();
    const LayerWeights& lw = model_->layers()[(size_t) layer];
    const int32_t slot = cfg.attn_slot[(size_t) layer];
    const int64_t D = cfg.n_embd;
    const int64_t Hq = cfg.n_head;
    const int64_t Hkv = cfg.layer_kv_heads[(size_t) layer] > 0 ? cfg.layer_kv_heads[(size_t) layer] : cfg.n_head_kv;
    const int64_t hd = cfg.head_dim;
    const int64_t gqa = Hq / Hkv;
    const float scale = 1.0f / std::sqrt((float) hd);

    matvec(lw.attn_q, x_norm, attn_q_.data());
    matvec(lw.attn_k, x_norm, attn_k_.data());
    matvec(lw.attn_v, x_norm, attn_v_.data());
    kv_store(slot, token_pos, attn_k_.data(), attn_v_.data());

    const int64_t seq_len = token_pos + 1;
    const size_t layer_off = (size_t) slot * (size_t) kv_stride_layer_;
    const bool f16_kv = (opt_.kv_dtype == KvDtype::FP16);

    pool_->parallel_for([&](int tid, int nt) {
        const int64_t h0 = (Hq * tid) / nt;
        const int64_t h1 = (Hq * (tid + 1)) / nt;
        for (int64_t h = h0; h < h1; ++h) {
            const float* qh = attn_q_.data() + h * hd;
            float* out_h = attn_ctx_.data() + h * hd;
            const int64_t hkv = h / gqa;
            std::memset(out_h, 0, (size_t) hd * sizeof(float));

            float m = -std::numeric_limits<float>::infinity();
            float l = 0.0f;
            for (int64_t t = 0; t < seq_len; ++t) {
                const size_t kv_off = layer_off + (size_t) t * (size_t) kv_stride_pos_ + (size_t) (hkv * hd);
                float score = 0.0f;
                if (f16_kv) {
                    score = dot_f16_f32(k_cache_f16_.data() + kv_off, qh, hd) * scale;
                } else {
                    score = dot_f32_f32(k_cache_f32_.data() + kv_off, qh, hd) * scale;
                }
                const float m_new = std::max(m, score);
                const float alpha = m == -std::numeric_limits<float>::infinity() ? 0.0f : std::exp(m - m_new);
                const float p = std::exp(score - m_new);
                l = l * alpha + p;
                if (f16_kv) {
                    const uint16_t* vh = v_cache_f16_.data() + kv_off;
                    for (int64_t d = 0; d < hd; ++d) {
                        out_h[d] = out_h[d] * alpha + p * strata::quant::fp16_to_fp32(vh[d]);
                    }
                } else {
                    const float* vh = v_cache_f32_.data() + kv_off;
                    for (int64_t d = 0; d < hd; ++d) {
                        out_h[d] = out_h[d] * alpha + p * vh[d];
                    }
                }
                m = m_new;
            }
            const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
            for (int64_t d = 0; d < hd; ++d) out_h[d] *= inv_l;
        }
    });

    matvec(lw.attn_output, attn_ctx_.data(), attn_out_.data());
    for (int64_t i = 0; i < D; ++i) residual[i] += attn_out_[(size_t) i];
}

void Nemotron3Engine::run_attn_batch(int64_t layer, const float* X_norm, int64_t pos0, int64_t B, float* R) {
    const Nemotron3Config& cfg = model_->config();
    const LayerWeights& lw = model_->layers()[(size_t) layer];
    const int32_t slot = cfg.attn_slot[(size_t) layer];
    const int64_t D = cfg.n_embd;
    const int64_t Hq = cfg.n_head;
    const int64_t Hkv = cfg.layer_kv_heads[(size_t) layer] > 0 ? cfg.layer_kv_heads[(size_t) layer] : cfg.n_head_kv;
    const int64_t hd = cfg.head_dim;
    const int64_t q_dim = Hq * hd;
    const int64_t kv_dim = Hkv * hd;
    const int64_t gqa = Hq / Hkv;
    const float scale = 1.0f / std::sqrt((float) hd);

    matmul(lw.attn_q, X_norm, B, battn_q_.data());
    matmul(lw.attn_k, X_norm, B, battn_k_.data());
    matmul(lw.attn_v, X_norm, B, battn_v_.data());

    for (int64_t b = 0; b < B; ++b) {
        kv_store(slot, pos0 + b, battn_k_.data() + b * kv_dim, battn_v_.data() + b * kv_dim);
    }

    const size_t layer_off = (size_t) slot * (size_t) kv_stride_layer_;
    const bool f16_kv = (opt_.kv_dtype == KvDtype::FP16);

    const int64_t total_jobs = B * Hq;
    pool_->parallel_for([&](int tid, int nt) {
        const int64_t j0 = (total_jobs * tid) / nt;
        const int64_t j1 = (total_jobs * (tid + 1)) / nt;
        for (int64_t job = j0; job < j1; ++job) {
            const int64_t b = job / Hq;
            const int64_t h = job % Hq;
            const int64_t seq_len = pos0 + b + 1;
            const float* qh = battn_q_.data() + b * q_dim + h * hd;
            float* out_h = battn_ctx_.data() + b * q_dim + h * hd;
            const int64_t hkv = h / gqa;
            std::memset(out_h, 0, (size_t) hd * sizeof(float));

            float m = -std::numeric_limits<float>::infinity();
            float l = 0.0f;
            for (int64_t t = 0; t < seq_len; ++t) {
                const size_t kv_off = layer_off + (size_t) t * (size_t) kv_stride_pos_ + (size_t) (hkv * hd);
                float score = 0.0f;
                if (f16_kv) {
                    score = dot_f16_f32(k_cache_f16_.data() + kv_off, qh, hd) * scale;
                } else {
                    score = dot_f32_f32(k_cache_f32_.data() + kv_off, qh, hd) * scale;
                }
                const float m_new = std::max(m, score);
                const float alpha = m == -std::numeric_limits<float>::infinity() ? 0.0f : std::exp(m - m_new);
                const float p = std::exp(score - m_new);
                l = l * alpha + p;
                if (f16_kv) {
                    const uint16_t* vh = v_cache_f16_.data() + kv_off;
                    for (int64_t d = 0; d < hd; ++d) {
                        out_h[d] = out_h[d] * alpha + p * strata::quant::fp16_to_fp32(vh[d]);
                    }
                } else {
                    const float* vh = v_cache_f32_.data() + kv_off;
                    for (int64_t d = 0; d < hd; ++d) {
                        out_h[d] = out_h[d] * alpha + p * vh[d];
                    }
                }
                m = m_new;
            }
            const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
            for (int64_t d = 0; d < hd; ++d) out_h[d] *= inv_l;
        }
    });

    matmul(lw.attn_output, battn_ctx_.data(), B, battn_out_.data());
    for (int64_t i = 0; i < B * D; ++i) R[i] += battn_out_[(size_t) i];
}

// ---------------------------------------------------------------------------
// Forward pass
// ---------------------------------------------------------------------------
bool Nemotron3Engine::forward_hidden_range(float* h_inout, int64_t pos0, int64_t count, std::string& err, bool single_step) {
    if (!model_) { err = "nemotron3: engine not initialized"; return false; }
    if (count <= 0) return true;
    if (pos0 < 0 || pos0 + count > max_ctx_) {
        err = "nemotron3: stage batch exceeds context";
        return false;
    }
#ifdef STRATA_NEMOTRON3_CUDA
    if (cuda_active_ && cuda_ctx_) {
        if (!cuda_forward_hidden(static_cast<CudaContext*>(cuda_ctx_), h_inout, pos0, count, false, nullptr, err))
            return false;
        pos_ = pos0 + count;
        return true;
    }
#endif
    const Nemotron3Config& cfg = model_->config();
    const int64_t D = cfg.n_embd;
    std::vector<float> norm_tmp;
    if (single_step && count == 1) {
        // Mirror forward_token() exact single-token accumulation order for bit-identical single- vs dual-CPU decode.
        for (int64_t l = layer_begin_; l < layer_end_; ++l) {
            const LayerWeights& lw = model_->layers()[(size_t) l];
            const float* nw = nullptr;
            if (lw.attn_norm.type == strata::quant::Type::F32) {
                nw = reinterpret_cast<const float*>(lw.attn_norm.data);
            } else {
                tensor_to_f32_flat(lw.attn_norm, norm_tmp);
                nw = norm_tmp.data();
            }
            rmsnorm_f32(h_inout, nw, x_norm_.data(), D, cfg.rms_eps);
            switch (lw.kind) {
                case LayerKind::Mamba:     run_mamba_step(l, x_norm_.data(), h_inout); break;
                case LayerKind::Moe:       run_moe_step(l, x_norm_.data(), h_inout); break;
                case LayerKind::Attention: run_attn_step(l, x_norm_.data(), pos0, h_inout); break;
                case LayerKind::DenseMlp:  run_dense_mlp_step(l, x_norm_.data(), h_inout); break;
            }
        }
        pos_ = pos0 + 1;
        return true;
    }
    const int64_t max_B = std::max(1, opt_.prefill_batch);
    int64_t offset = 0;
    while (offset < count) {
        const int64_t B = std::min(max_B, count - offset);
        float* cur = h_inout + offset * D;
        {
            for (int64_t l = layer_begin_; l < layer_end_; ++l) {
                const LayerWeights& lw = model_->layers()[(size_t) l];
                const float* nw = nullptr;
                if (lw.attn_norm.type == strata::quant::Type::F32) {
                    nw = reinterpret_cast<const float*>(lw.attn_norm.data);
                } else {
                    tensor_to_f32_flat(lw.attn_norm, norm_tmp);
                    nw = norm_tmp.data();
                }
                for (int64_t b = 0; b < B; ++b) {
                    rmsnorm_f32(cur + b * D, nw, bx_norm_.data() + b * D, D, cfg.rms_eps);
                }
                switch (lw.kind) {
                    case LayerKind::Mamba:    run_mamba_batch(l, bx_norm_.data(), B, cur); break;
                    case LayerKind::Moe:      run_moe_batch(l, bx_norm_.data(), B, cur); break;
                    case LayerKind::Attention: run_attn_batch(l, bx_norm_.data(), pos0 + offset, B, cur); break;
                    case LayerKind::DenseMlp:
                        for (int64_t b = 0; b < B; ++b) run_dense_mlp_step(l, bx_norm_.data() + b * D, cur + b * D);
                        break;
                }
            }
        }
        offset += B;
    }
    pos_ = pos0 + count;
    return true;
}

bool Nemotron3Engine::forward_token(int32_t token_id, bool compute_logits, std::string& err) {
    if (!model_) {
        err = "nemotron3: engine not initialized";
        return false;
    }
    if (pos_ >= max_ctx_) {
        err = "nemotron3: context overflow (" + std::to_string(pos_) + " >= " + std::to_string(max_ctx_) + ")";
        return false;
    }
    const Nemotron3Config& cfg = model_->config();
    const int64_t D = cfg.n_embd;

#ifdef STRATA_NEMOTRON3_CUDA
    if (cuda_active_ && cuda_ctx_) {
        if (!remote_) {
            if (!cuda_forward_token(static_cast<CudaContext*>(cuda_ctx_), token_id, pos_, compute_logits,
                                    compute_logits ? logits_.data() : nullptr, err)) {
                return false;
            }
        } else {
            embed_lookup(token_id, x_cur_.data());
            if (!cuda_forward_hidden(static_cast<CudaContext*>(cuda_ctx_), x_cur_.data(), pos_, 1, false, nullptr, err))
                return false;
            if (!static_cast<RemoteStageClient*>(remote_)->step(pos_, 1, x_cur_.data(), err))
                return false;
            if (compute_logits && !cuda_compute_head(static_cast<CudaContext*>(cuda_ctx_), x_cur_.data(), logits_.data(), err))
                return false;
        }
        history_.push_back(token_id);
        ++pos_;
        return true;
    }
#endif

    embed_lookup(token_id, x_cur_.data());

    std::vector<float> norm_tmp;
    for (int64_t l = layer_begin_; l < layer_end_; ++l) {
        const LayerWeights& lw = model_->layers()[(size_t) l];
        const float* nw = nullptr;
        if (lw.attn_norm.type == strata::quant::Type::F32) {
            nw = reinterpret_cast<const float*>(lw.attn_norm.data);
        } else {
            tensor_to_f32_flat(lw.attn_norm, norm_tmp);
            nw = norm_tmp.data();
        }
        rmsnorm_f32(x_cur_.data(), nw, x_norm_.data(), D, cfg.rms_eps);

        switch (lw.kind) {
            case LayerKind::Mamba:
                run_mamba_step(l, x_norm_.data(), x_cur_.data());
                break;
            case LayerKind::Moe:
                run_moe_step(l, x_norm_.data(), x_cur_.data());
                break;
            case LayerKind::Attention:
                run_attn_step(l, x_norm_.data(), pos_, x_cur_.data());
                break;
            case LayerKind::DenseMlp:
                run_dense_mlp_step(l, x_norm_.data(), x_cur_.data());
                break;
        }
    }

    if (remote_) {
        if (!static_cast<RemoteStageClient*>(remote_)->step(pos_, 1, x_cur_.data(), err, /*single_step=*/true)) return false;
    }

    if (compute_logits) {
        const float* onw = nullptr;
        if (model_->output_norm().type == strata::quant::Type::F32) {
            onw = reinterpret_cast<const float*>(model_->output_norm().data);
        } else {
            tensor_to_f32_flat(model_->output_norm(), norm_tmp);
            onw = norm_tmp.data();
        }
        rmsnorm_f32(x_cur_.data(), onw, x_norm_.data(), D, cfg.rms_eps);
        matvec(model_->output(), x_norm_.data(), logits_.data());
    }

    history_.push_back(token_id);
    ++pos_;
    return true;
}

bool Nemotron3Engine::forward_token_greedy(int32_t token_id, int32_t& out_next, std::string& err) {
    if (!model_) {
        err = "nemotron3: engine not initialized";
        return false;
    }
    if (pos_ >= max_ctx_) {
        err = "nemotron3: context overflow (" + std::to_string(pos_) + " >= " + std::to_string(max_ctx_) + ")";
        return false;
    }
#ifdef STRATA_NEMOTRON3_CUDA
    if (cuda_active_ && cuda_ctx_) {
        if (!remote_) {
            if (!cuda_forward_token_argmax(static_cast<CudaContext*>(cuda_ctx_), token_id, pos_, out_next, err)) {
                return false;
            }
        } else {
            embed_lookup(token_id, x_cur_.data());
            if (!cuda_forward_hidden(static_cast<CudaContext*>(cuda_ctx_), x_cur_.data(), pos_, 1, false, nullptr, err))
                return false;
            if (!static_cast<RemoteStageClient*>(remote_)->step(pos_, 1, x_cur_.data(), err))
                return false;
            if (!cuda_compute_head_argmax(static_cast<CudaContext*>(cuda_ctx_), x_cur_.data(), out_next, err))
                return false;
        }
        history_.push_back(token_id);
        ++pos_;
        return true;
    }
#endif
    if (!forward_token(token_id, true, err)) return false;
    for (float v : logits_) {
        if (!std::isfinite(v)) {
            out_next = -1;
            return true;
        }
    }
    SampleParams greedy{};
    greedy.temperature = 0.0f;
    uint64_t rng = 0;
    out_next = sample_next(greedy, rng);
    return true;
}

bool Nemotron3Engine::forward_batch(const int32_t* ids, int64_t count, bool compute_logits, std::string& err) {
    if (count <= 0) return true;
    if (count == 1) {
        return forward_token(ids[0], compute_logits, err);
    }
    if (pos_ + count > max_ctx_) {
        err = "nemotron3: batch exceeds context (" + std::to_string(pos_ + count) + " > " + std::to_string(max_ctx_) + ")";
        return false;
    }

    const Nemotron3Config& cfg = model_->config();
    const int64_t D = cfg.n_embd;
    const int64_t max_B = std::max(1, opt_.prefill_batch);

#ifdef STRATA_NEMOTRON3_CUDA
    if (cuda_active_ && cuda_ctx_) {
        if (!remote_) {
            int64_t offset = 0;
            while (offset < count) {
                const int64_t B = std::min<int64_t>(max_B, count - offset);
                const int64_t pos0 = pos_;
                for (int64_t b = 0; b < B; ++b) embed_lookup(ids[offset + b], bx_cur_.data() + b * D);
                const bool want_logits = compute_logits && (offset + B == count);
                if (!cuda_forward_hidden(static_cast<CudaContext*>(cuda_ctx_), bx_cur_.data(), pos0, B,
                                         want_logits, want_logits ? logits_.data() : nullptr, err))
                    return false;
                for (int64_t b = 0; b < B; ++b) history_.push_back(ids[offset + b]);
                pos_ += B;
                offset += B;
            }
            return true;
        }
        // Remote CUDA prefill: send chunked batches of max_B tokens in ONE network round-trip!
        int64_t offset = 0;
        while (offset < count) {
            const int64_t B = std::min(max_B, count - offset);
            const int64_t pos0 = pos_;
            for (int64_t b = 0; b < B; ++b) embed_lookup(ids[offset + b], bx_cur_.data() + b * D);
            if (!cuda_forward_hidden(static_cast<CudaContext*>(cuda_ctx_), bx_cur_.data(), pos0, B, false, nullptr, err))
                return false;
            if (!static_cast<RemoteStageClient*>(remote_)->step(pos0, B, bx_cur_.data(), err))
                return false;
            for (int64_t b = 0; b < B; ++b) history_.push_back(ids[offset + b]);
            pos_ += B;
            offset += B;
            if (compute_logits && offset == count) {
                if (!cuda_compute_head(static_cast<CudaContext*>(cuda_ctx_), bx_cur_.data() + (B - 1) * D, logits_.data(), err))
                    return false;
            }
        }
        return true;
    }
#endif

    std::vector<float> norm_tmp;

    int64_t offset = 0;
    while (offset < count) {
        const int64_t B = std::min(max_B, count - offset);
        const int64_t pos0 = pos_;
        for (int64_t b = 0; b < B; ++b) {
            embed_lookup(ids[offset + b], bx_cur_.data() + b * D);
        }

        for (int64_t l = layer_begin_; l < layer_end_; ++l) {
            const LayerWeights& lw = model_->layers()[(size_t) l];
            const float* nw = nullptr;
            if (lw.attn_norm.type == strata::quant::Type::F32) {
                nw = reinterpret_cast<const float*>(lw.attn_norm.data);
            } else {
                tensor_to_f32_flat(lw.attn_norm, norm_tmp);
                nw = norm_tmp.data();
            }
            for (int64_t b = 0; b < B; ++b) {
                rmsnorm_f32(bx_cur_.data() + b * D, nw, bx_norm_.data() + b * D, D, cfg.rms_eps);
            }

            switch (lw.kind) {
                case LayerKind::Mamba:
                    run_mamba_batch(l, bx_norm_.data(), B, bx_cur_.data());
                    break;
                case LayerKind::Moe:
                    run_moe_batch(l, bx_norm_.data(), B, bx_cur_.data());
                    break;
                case LayerKind::Attention:
                    run_attn_batch(l, bx_norm_.data(), pos0, B, bx_cur_.data());
                    break;
                case LayerKind::DenseMlp:
                    for (int64_t b = 0; b < B; ++b) {
                        run_dense_mlp_step(l, bx_norm_.data() + b * D, bx_cur_.data() + b * D);
                    }
                    break;
            }
        }

        if (remote_) {
            if (!static_cast<RemoteStageClient*>(remote_)->step(pos0, B, bx_cur_.data(), err)) return false;
        }

        for (int64_t b = 0; b < B; ++b) {
            history_.push_back(ids[offset + b]);
        }
        pos_ += B;
        offset += B;

        if (compute_logits && offset == count) {
            const float* last_x = bx_cur_.data() + (B - 1) * D;
            const float* onw = nullptr;
            if (model_->output_norm().type == strata::quant::Type::F32) {
                onw = reinterpret_cast<const float*>(model_->output_norm().data);
            } else {
                tensor_to_f32_flat(model_->output_norm(), norm_tmp);
                onw = norm_tmp.data();
            }
            rmsnorm_f32(last_x, onw, x_norm_.data(), D, cfg.rms_eps);
            matvec(model_->output(), x_norm_.data(), logits_.data());
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------
int32_t Nemotron3Engine::sample_next(const SampleParams& sp, uint64_t& rng_state) const {
    const int64_t V = (int64_t) logits_.size();
    if (V <= 0) return 0;

    if (sp.temperature <= 0.0f) {
        int32_t best = 0;
        float best_v = logits_[0];
        for (int64_t i = 1; i < V; ++i) {
            if (logits_[(size_t) i] > best_v) {
                best_v = logits_[(size_t) i];
                best = (int32_t) i;
            }
        }
        return best;
    }

    const int64_t K = (sp.top_k > 0 && sp.top_k < V) ? sp.top_k : V;
    std::vector<int32_t> idx((size_t) V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int32_t a, int32_t b) {
        return logits_[(size_t) a] > logits_[(size_t) b] ||
               (logits_[(size_t) a] == logits_[(size_t) b] && a < b);
    });

    const double inv_t = 1.0 / (double) sp.temperature;
    const double max_l = (double) logits_[(size_t) idx[0]];
    std::vector<double> probs((size_t) K);
    double sum = 0.0;
    for (int64_t i = 0; i < K; ++i) {
        probs[(size_t) i] = std::exp(((double) logits_[(size_t) idx[(size_t) i]] - max_l) * inv_t);
        sum += probs[(size_t) i];
    }
    const double p0 = probs[0] / sum;
    int64_t cut = K;
    if (sp.min_p > 0.0f) {
        const double thresh = p0 * (double) sp.min_p;
        for (int64_t i = 1; i < cut; ++i) {
            if (probs[(size_t) i] / sum < thresh) { cut = i; break; }
        }
    }
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double acc = 0.0;
        for (int64_t i = 0; i < cut; ++i) {
            acc += probs[(size_t) i] / sum;
            if (acc >= (double) sp.top_p) { cut = i + 1; break; }
        }
    }
    cut = std::max<int64_t>(1, cut);
    double z = 0.0;
    for (int64_t i = 0; i < cut; ++i) z += probs[(size_t) i];
    double r = uniform01(rng_state) * z;
    for (int64_t i = 0; i < cut; ++i) {
        r -= probs[(size_t) i];
        if (r <= 0.0) return idx[(size_t) i];
    }
    return idx[(size_t) (cut - 1)];
}

}  // namespace strata::nemotron3
