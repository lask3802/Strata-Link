// engine/src/nemotron3/nemotron3_model.hpp - Nemotron Cascade 3 (nemotron_h_moe) GGUF metadata & tensor views.
//
// Zero-copy mmap loader using Strata's GgufModel + strata::quant::Type table (no ggml dependency).
// Supports the 52-layer NVIDIA Nemotron-Labs-Cascade-3-30B-A3B hybrid architecture (23 Mamba-2 + 23 ReLU^2 MoE
// + 6 NoPE GQA attention layers) as well as miniature synthetic fixtures with arbitrary layer patterns.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "strata/artifact/gguf_reader.hpp"
#include "strata/quant/types.hpp"

namespace strata::nemotron3 {

enum class LayerKind : uint8_t {
    Mamba = 0,
    Moe = 1,
    Attention = 2,
    DenseMlp = 3,
};

struct Nemotron3Config {
    std::string arch;
    std::string model_name;
    int64_t n_layers = 0;
    int64_t n_embd = 0;
    int64_t max_context = 0;
    int64_t n_vocab = 0;
    float rms_eps = 1e-5f;

    // Attention (NoPE GQA)
    int64_t n_head = 0;
    int64_t n_head_kv = 0;      ///< non-zero KV head count on Attention layers
    int64_t head_dim = 128;
    bool use_rope = false;
    float rope_freq_base = 10000.0f;
    int64_t rope_dim = 0;

    // Mamba-2 SSD
    int64_t ssm_conv_kernel = 4;
    int64_t ssm_state_size = 128;
    int64_t ssm_group_count = 8;
    int64_t ssm_inner_size = 4096;
    int64_t ssm_num_heads = 64;   ///< GGUF ssm.time_step_rank
    int64_t ssm_head_dim = 64;    ///< ssm_inner_size / ssm_num_heads
    int64_t ssm_conv_dim = 6144;  ///< ssm_inner_size + 2 * ssm_group_count * ssm_state_size
    int64_t ssm_in_dim = 10304;   ///< ssm_inner_size + ssm_conv_dim + ssm_num_heads

    // MoE (ReLU^2, 2 matrices per expert: up + down)
    int64_t n_expert = 0;
    int64_t n_expert_used = 0;
    int64_t n_expert_shared = 0;
    int64_t n_expert_group = 1;
    int64_t n_expert_group_used = 1;
    int64_t expert_ff = 0;
    int64_t shared_ff = 0;
    bool expert_weights_norm = true;
    float expert_weights_scale = 1.0f;

    // Special token IDs from GGUF metadata
    int32_t bos_token_id = 1;
    int32_t eos_token_id = 11;
    int32_t pad_token_id = 11;
    bool add_bos_token = true;

    // Per-layer layout
    std::vector<LayerKind> layer_kind;
    std::vector<int64_t> layer_ff;        ///< per-layer FFN intermediate dim (0 for non-MLP/MoE)
    std::vector<int64_t> layer_kv_heads;  ///< per-layer KV heads (0 for non-Attention)
    std::vector<int32_t> mamba_slot;      ///< index in 0..n_mamba-1, or -1
    std::vector<int32_t> attn_slot;       ///< index in 0..n_attn-1, or -1
    int64_t n_mamba = 0;
    int64_t n_moe = 0;
    int64_t n_attn = 0;
    int64_t n_mlp = 0;

    std::string pattern_string() const;
};

struct TensorView {
    const uint8_t* data = nullptr;
    strata::quant::Type type = strata::quant::Type::F32;
    int64_t ne0 = 0;          ///< innermost dimension (columns / input dim for 2D weights)
    int64_t ne1 = 1;          ///< rows (output dim for 2D weights)
    int64_t ne2 = 1;          ///< experts (128 for 3D routed expert stacks)
    size_t row_bytes = 0;     ///< bytes per row of ne0 elements
    size_t slice_bytes = 0;   ///< bytes per 2D slice (ne1 * row_bytes)

    bool valid() const { return data != nullptr && ne0 > 0 && ne1 > 0 && ne2 > 0; }
    const uint8_t* row(int64_t r, int64_t slice = 0) const {
        return data + (size_t) slice * slice_bytes + (size_t) r * row_bytes;
    }
    const uint8_t* expert_slice(int64_t e) const { return data + (size_t) e * slice_bytes; }
};

struct LayerWeights {
    LayerKind kind = LayerKind::Mamba;
    TensorView attn_norm;  ///< [n_embd], F32 (pre-norm on every block)

    // Mamba-2
    TensorView ssm_in;          ///< [n_embd, ssm_in_dim]
    TensorView ssm_conv1d_w;    ///< [conv_k, ssm_conv_dim], F32
    TensorView ssm_conv1d_b;    ///< [ssm_conv_dim], F32 (optional)
    TensorView ssm_dt_bias;     ///< [ssm_num_heads], F32
    TensorView ssm_a;           ///< [1, ssm_num_heads] or [ssm_num_heads], F32 (already -exp(A_log))
    TensorView ssm_d;           ///< [1, ssm_num_heads] or [ssm_num_heads], F32
    TensorView ssm_norm;        ///< [group_size, n_groups] or [ssm_inner_size], F32
    TensorView ssm_out;         ///< [ssm_inner_size, n_embd]

    // MoE
    TensorView ffn_gate_inp;    ///< [n_embd, n_expert], F32
    TensorView exp_probs_b;     ///< [n_expert], F32 (optional bias for routing selection)
    TensorView ffn_up_exps;     ///< [n_embd, expert_ff, n_expert]
    TensorView ffn_down_exps;   ///< [expert_ff, n_embd, n_expert]
    TensorView ffn_up_shexp;    ///< [n_embd, shared_ff]
    TensorView ffn_down_shexp;  ///< [shared_ff, n_embd]

    // Dense MLP fallback (if pattern has '-')
    TensorView ffn_up;          ///< [n_embd, ff]
    TensorView ffn_down;        ///< [ff, n_embd]

    // Attention (NoPE GQA)
    TensorView attn_q;          ///< [n_embd, n_head * head_dim]
    TensorView attn_k;          ///< [n_embd, n_head_kv * head_dim]
    TensorView attn_v;          ///< [n_embd, n_head_kv * head_dim]
    TensorView attn_output;     ///< [n_head * head_dim, n_embd]
};

class Nemotron3Model {
public:
    bool load(const std::string& path, std::string& err);

    const Nemotron3Config& config() const { return cfg_; }
    const TensorView& token_embd() const { return token_embd_; }
    const TensorView& output_norm() const { return output_norm_; }
    const TensorView& output() const { return output_; }
    const std::vector<LayerWeights>& layers() const { return layers_; }
    const strata::GgufModel& shards() const { return *gguf_; }
    const std::string& path() const { return path_; }
    uint64_t total_weight_bytes() const { return total_bytes_; }

    /// Single-line machine-readable summary for `strata-nemotron3 --info FILE --kv`.
    std::string info_kv() const;

private:
    std::unique_ptr<strata::GgufModel> gguf_;
    std::string path_;
    Nemotron3Config cfg_;
    TensorView token_embd_;
    TensorView output_norm_;
    TensorView output_;
    std::vector<LayerWeights> layers_;
    uint64_t total_bytes_ = 0;
};

}  // namespace strata::nemotron3
