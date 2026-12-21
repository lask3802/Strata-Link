// engine/src/nemotron3/nemotron3_engine.hpp - Nemotron Cascade 3 (nemotron_h_moe) CPU/CUDA inference engine.
//
// Implements exact NemotronHForCausalLM forward pass:
//   - Pre-norm RMSNorm (eps = 1e-5) + residual connection per block
//   - Mamba-2 SSD layers: in_proj -> depthwise conv1d(k=4) + SiLU -> FP32 SSM recurrence (64 heads x 64 dim x 128 state)
//     -> MambaRMSNormGated(group_size=512, norm_before_gate=false) -> out_proj
//   - MoE layers: FP32 sigmoid router + e_score_correction_bias top-6 selection, normalized x routed_scaling_factor,
//     ReLU^2 routed experts (up + down) + ReLU^2 shared expert
//   - NoPE GQA Attention layers: 32 Q / 2 KV x 128 head_dim, causal SDPA, FP16 or FP32 KV cache
//   - Prefix checkpointing / resume across turns (Mamba conv+SSM state + KV length)
#pragma once

#include "nemotron3_model.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::nemotron3 {

enum class KvDtype : uint8_t {
    FP16 = 0,
    FP32 = 1,
};

struct EngineOptions {
    int64_t max_context = 16384;
    int threads = 0;               ///< 0 = auto (physical cores)
    KvDtype kv_dtype = KvDtype::FP16;
    bool use_cuda = false;
    bool cuda_fast = false;        ///< opt-in fast CUDA kernels (__dp4a Q8_0S, device Top-K, tiled prefill)
    int cuda_device = 0;
    int prefill_batch = 16;        ///< micro-batch size for prefill matmul weight reuse
    int64_t layer_begin = 0;       ///< first layer owned by this process (default 0)
    int64_t layer_end = -1;        ///< exclusive last layer (-1 = n_layers)
    bool load_head = true;         ///< false on --stage-worker (skips output head VRAM)
    std::string remote_stage;      ///< HOST:PORT of remote stage worker (empty = local)
    bool allow_plain_tcp = false;  ///< opt-in plain TCP when STRATA_STAGE_TLS is unset
};

struct SessionSnapshot {
    int64_t pos = 0;
    uint64_t remote_ckpt_id = 0;
    std::vector<int32_t> tokens;
    std::vector<float> conv_state;  ///< [n_mamba][ssm_conv_dim][conv_k - 1]
    std::vector<float> ssm_state;   ///< [n_mamba][ssm_num_heads * ssm_head_dim * ssm_state_size]
};

struct SampleParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int top_k = 0;
    uint64_t seed = 42;
};

class ThreadPool {
public:
    explicit ThreadPool(int n_threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return n_threads_; }

    /// Execute fn(tid, n_threads) across [0, n_threads), including calling thread (tid = 0).
    void parallel_for(const std::function<void(int, int)>& fn);

private:
    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    const std::function<void(int, int)>* cur_fn_ = nullptr;
    uint64_t gen_ = 0;
    std::atomic<int> remaining_{0};
    bool stop_ = false;
};

class Nemotron3Engine {
public:
    Nemotron3Engine() = default;
    ~Nemotron3Engine();

    bool init(const Nemotron3Model* model, const EngineOptions& opt, std::string& err);

    const Nemotron3Model& model() const { return *model_; }
    const Nemotron3Config& config() const { return model_->config(); }
    int64_t max_context() const { return max_ctx_; }
    int64_t pos() const { return pos_; }
    int threads() const { return pool_ ? pool_->size() : 1; }
    bool cuda_active() const { return cuda_active_; }
    const char* backend_name() const { return cuda_active_ ? (opt_.cuda_fast ? "cuda-fast" : "cuda") : "cpu"; }

    /// Reset all recurrent Mamba states and KV cache length to 0.
    void reset();

    /// Snapshot current recurrent state & token history (for prefix rewind / multi-turn reuse).
    SessionSnapshot snapshot() const;

    /// Restore recurrent state & KV position from a snapshot whose KV prefix is still intact.
    bool restore(const SessionSnapshot& snap);

    /// Forward a single token at current pos_, advancing pos_ by 1.
    /// If compute_logits is true, populates logits() of length n_vocab.
    bool forward_token(int32_t token_id, bool compute_logits, std::string& err);

    /// Lossless greedy fast-path: forward a single token and return its argmax token ID directly
    /// (on CUDA, executes argmax on device and transfers only 4 bytes instead of n_vocab floats).
    /// Sets out_next = -1 if any logit is non-finite.
    bool forward_token_greedy(int32_t token_id, int32_t& out_next, std::string& err);

    /// Forward a sequence of tokens [ids, ids + count), computing logits only for the final token if compute_logits.
    bool forward_batch(const int32_t* ids, int64_t count, bool compute_logits, std::string& err);

    /// Worker entry point: run owned layers [layer_begin_, layer_end_) on exact FP32 h_inout[count * n_embd] in-place.
    bool forward_hidden_range(float* h_inout, int64_t pos0, int64_t count, std::string& err, bool single_step = false);

    int64_t layer_begin() const { return layer_begin_; }
    int64_t layer_end() const { return layer_end_; }
    bool has_remote_stage() const { return remote_ != nullptr; }
    std::string remote_peer_desc() const;
    uint64_t model_hash() const;

    const std::vector<float>& logits() const { return logits_; }
    const std::vector<int32_t>& history() const { return history_; }

    /// Sample next token from logits() using SampleParams (temperature <= 0 -> deterministic argmax).
    int32_t sample_next(const SampleParams& sp, uint64_t& rng_state) const;

private:
    // CPU execution helpers
    void matvec(const TensorView& w, const float* x, float* out, int64_t slice = 0);
    void matmul(const TensorView& w, const float* X, int64_t B, float* Y, int64_t slice = 0);
    void embed_lookup(int32_t token_id, float* out);
    void run_mamba_step(int64_t layer, const float* x_norm, float* residual);
    void run_mamba_batch(int64_t layer, const float* X_norm, int64_t B, float* R);
    void run_moe_step(int64_t layer, const float* x_norm, float* residual);
    void run_moe_batch(int64_t layer, const float* X_norm, int64_t B, float* R);
    void run_dense_mlp_step(int64_t layer, const float* x_norm, float* residual);
    void run_attn_step(int64_t layer, const float* x_norm, int64_t token_pos, float* residual);
    void run_attn_batch(int64_t layer, const float* X_norm, int64_t pos0, int64_t B, float* R);
    void kv_store(int32_t attn_slot, int64_t token_pos, const float* k, const float* v);
    void quantize_act(strata::quant::Type wtype, const float* x, int64_t n, std::vector<uint8_t>& buf);

    const Nemotron3Model* model_ = nullptr;
    EngineOptions opt_{};
    int64_t max_ctx_ = 0;
    int64_t pos_ = 0;
    int64_t layer_begin_ = 0;
    int64_t layer_end_ = 0;
    bool load_head_ = true;
    bool cuda_active_ = false;
    void* cuda_ctx_ = nullptr;
    void* remote_ = nullptr;
    mutable uint64_t next_remote_ckpt_id_ = 1;
    std::unique_ptr<ThreadPool> pool_;
    std::vector<int32_t> history_;

    // Mamba-2 states
    std::vector<float> conv_state_;  ///< [n_mamba][ssm_conv_dim][conv_k - 1]
    std::vector<float> ssm_state_;   ///< [n_mamba][ssm_num_heads * ssm_head_dim * ssm_state_size]

    // Attention KV cache (only 6 layers x 2 KV heads x 128 = tiny!)
    std::vector<uint16_t> k_cache_f16_;
    std::vector<uint16_t> v_cache_f16_;
    std::vector<float> k_cache_f32_;
    std::vector<float> v_cache_f32_;
    int64_t kv_stride_pos_ = 0;     ///< n_head_kv * head_dim
    int64_t kv_stride_layer_ = 0;   ///< max_ctx_ * kv_stride_pos_

    // Scratch buffers (single-token + micro-batch)
    std::vector<float> x_cur_;
    std::vector<float> x_norm_;
    std::vector<float> mamba_proj_;
    std::vector<float> mamba_conv_out_;
    std::vector<float> mamba_y_;
    std::vector<float> mamba_out_;
    std::vector<float> moe_router_;
    std::vector<float> moe_up_;
    std::vector<float> moe_down_;
    std::vector<float> moe_sh_up_;
    std::vector<float> moe_acc_;
    std::vector<float> attn_q_;
    std::vector<float> attn_k_;
    std::vector<float> attn_v_;
    std::vector<float> attn_ctx_;
    std::vector<float> attn_out_;
    std::vector<float> logits_;
    std::vector<uint8_t> act_buf_;
    std::vector<uint8_t> act_batch_buf_;

    // Batch scratch
    std::vector<float> bx_cur_;
    std::vector<float> bx_norm_;
    std::vector<float> bmamba_proj_;
    std::vector<float> bmamba_y_;
    std::vector<float> bmamba_out_;
    std::vector<float> bmoe_router_;
    std::vector<float> bmoe_up_;
    std::vector<float> bmoe_down_;
    std::vector<float> bmoe_sh_up_;
    std::vector<float> bmoe_sh_down_;
    std::vector<float> battn_q_;
    std::vector<float> battn_k_;
    std::vector<float> battn_v_;
    std::vector<float> battn_ctx_;
    std::vector<float> battn_out_;
};

}  // namespace strata::nemotron3
