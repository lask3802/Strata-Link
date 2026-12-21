// engine/src/nemotron3/nemotron3_model.cpp - GGUF metadata parser & zero-copy weight loader for Nemotron Cascade 3.
#include "nemotron3_model.hpp"

#include <cmath>
#include <cstdio>
#include <sstream>

namespace strata::nemotron3 {

namespace {

int64_t meta_i64(const strata::GgufFile& f, const std::string& key, int64_t fallback = -1) {
    const auto* v = f.get(key);
    if (!v || !v->is_num()) return fallback;
    if (v->type == strata::MetaType::F32 || v->type == strata::MetaType::F64) return (int64_t) std::llround(v->f);
    return (int64_t) v->u;
}

float meta_f32(const strata::GgufFile& f, const std::string& key, float fallback) {
    const auto* v = f.get(key);
    if (!v || !v->is_num()) return fallback;
    return (float) v->num();
}

bool meta_bool(const strata::GgufFile& f, const std::string& key, bool fallback) {
    const auto* v = f.get(key);
    if (!v || !v->is_num()) return fallback;
    return v->u != 0;
}

std::string meta_str(const strata::GgufFile& f, const std::string& key, const std::string& fallback = "") {
    const auto* v = f.get(key);
    if (!v || v->type != strata::MetaType::STRING) return fallback;
    return v->s;
}

std::vector<int64_t> meta_i64_array(const strata::GgufFile& f, const std::string& key, int64_t n_layers,
                                    int64_t scalar_fallback = 0) {
    const auto* v = f.get(key);
    if (!v) return std::vector<int64_t>((size_t) n_layers, scalar_fallback);
    if (v->is_num()) return std::vector<int64_t>((size_t) n_layers, (int64_t) v->u);
    if (v->type == strata::MetaType::ARRAY) {
        std::vector<int64_t> out;
        out.reserve((size_t) n_layers);
        for (size_t i = 0; i < v->items.size() && (int64_t) i < n_layers; ++i) {
            out.push_back((int64_t) v->items[i].u);
        }
        while ((int64_t) out.size() < n_layers) out.push_back(scalar_fallback);
        return out;
    }
    return std::vector<int64_t>((size_t) n_layers, scalar_fallback);
}

bool make_view(const strata::GgufModel& m, const std::string& name, TensorView& out,
               int64_t exp_ne0, int64_t exp_ne1, int64_t exp_ne2, bool required, std::string& err,
               uint64_t& total_bytes) {
    size_t shard_idx = 0;
    const strata::TensorInfo* ti = m.find(name, &shard_idx);
    if (!ti) {
        if (required) {
            err = "nemotron3: missing required tensor '" + name + "'";
            return false;
        }
        return true;
    }
    const strata::GgufFile* shard = &m.shard(shard_idx);
    const auto* tinfo = strata::quant::type_info((int) ti->type);
    if (!tinfo) {
        err = "nemotron3: unsupported tensor quant type " + std::to_string(ti->type) + " on '" + name + "'";
        return false;
    }
    const int64_t d0 = ti->shape.size() >= 1 ? (int64_t) ti->shape[0] : 1;
    const int64_t d1 = ti->shape.size() >= 2 ? (int64_t) ti->shape[1] : 1;
    const int64_t d2 = ti->shape.size() >= 3 ? (int64_t) ti->shape[2] : 1;
    // Allow 1D/2D flattened equivalents when exp_ne1 == 1 and exp_ne2 == 1 (e.g. ssm_a [1, 64] vs [64], ssm_norm [512, 8] vs [4096]).
    const bool exact = (d0 == exp_ne0 && d1 == exp_ne1 && d2 == exp_ne2);
    const bool flat_1d = (exp_ne1 == 1 && exp_ne2 == 1 && (int64_t) ti->elements() == exp_ne0 &&
                          tinfo->blck == 1);
    if (!exact && !flat_1d) {
        err = "nemotron3: shape mismatch on '" + name + "': got [" + std::to_string(d0) + ", " +
              std::to_string(d1) + ", " + std::to_string(d2) + "], expected [" + std::to_string(exp_ne0) + ", " +
              std::to_string(exp_ne1) + ", " + std::to_string(exp_ne2) + "]";
        return false;
    }
    const int64_t ne0 = flat_1d ? exp_ne0 : d0;
    const int64_t ne1 = flat_1d ? 1 : d1;
    const int64_t ne2 = flat_1d ? 1 : d2;
    const size_t rb = strata::quant::row_bytes((int) ti->type, ne0);
    if (rb == 0) {
        err = "nemotron3: tensor '" + name + "' ne0=" + std::to_string(ne0) +
              " is not divisible by block size " + std::to_string(tinfo->blck) + " for " + tinfo->name;
        return false;
    }
    const size_t sb = (size_t) ne1 * rb;
    const size_t bytes = (size_t) ne2 * sb;
    const uint64_t end_off = shard->data_start() + ti->offset + bytes;
    if (end_off > shard->file_size()) {
        err = "nemotron3: tensor '" + name + "' extends past end of GGUF file";
        return false;
    }
    out.data = shard->tensor_data(*ti);
    out.type = tinfo->type;
    out.ne0 = ne0;
    out.ne1 = ne1;
    out.ne2 = ne2;
    out.row_bytes = rb;
    out.slice_bytes = sb;
    total_bytes += bytes;
    return true;
}

}  // namespace

std::string Nemotron3Config::pattern_string() const {
    std::string p;
    p.reserve(layer_kind.size());
    for (LayerKind k : layer_kind) {
        switch (k) {
            case LayerKind::Mamba: p.push_back('M'); break;
            case LayerKind::Moe: p.push_back('E'); break;
            case LayerKind::Attention: p.push_back('*'); break;
            case LayerKind::DenseMlp: p.push_back('-'); break;
        }
    }
    return p;
}

bool Nemotron3Model::load(const std::string& path, std::string& err) {
    try {
        gguf_ = std::make_unique<strata::GgufModel>(strata::GgufModel::open(path));
    } catch (const std::exception& e) {
        err = std::string("nemotron3: open GGUF failed: ") + e.what();
        return false;
    }
    path_ = path;
    total_bytes_ = 0;

    const strata::GgufFile& meta = gguf_->meta();
    const std::string arch = meta_str(meta, "general.architecture");
    if (arch != "nemotron_h_moe" && arch != "nemotron_h") {
        err = "nemotron3: expected general.architecture 'nemotron_h_moe' or 'nemotron_h', got '" + arch + "'";
        return false;
    }

    const std::string p = arch + ".";
    cfg_ = Nemotron3Config{};
    cfg_.arch = arch;
    cfg_.model_name = meta_str(meta, "general.name", "Nemotron-Cascade-3");
    cfg_.n_layers = meta_i64(meta, p + "block_count", 0);
    cfg_.n_embd = meta_i64(meta, p + "embedding_length", 0);
    cfg_.max_context = meta_i64(meta, p + "context_length", 131072);
    cfg_.n_vocab = meta_i64(meta, p + "vocab_size", 0);
    if (cfg_.n_vocab <= 0) {
        if (const auto* tok = meta.get("tokenizer.ggml.tokens"); tok && tok->type == strata::MetaType::ARRAY) {
            cfg_.n_vocab = (int64_t) tok->count;
        }
    }
    cfg_.rms_eps = meta_f32(meta, p + "attention.layer_norm_rms_epsilon",
                            meta_f32(meta, p + "attention.layer_norm_epsilon", 1e-5f));

    if (cfg_.n_layers <= 0 || cfg_.n_embd <= 0) {
        err = "nemotron3: invalid block_count (" + std::to_string(cfg_.n_layers) + ") or embedding_length (" +
              std::to_string(cfg_.n_embd) + ")";
        return false;
    }

    // Attention params
    cfg_.n_head = meta_i64(meta, p + "attention.head_count", 0);
    cfg_.head_dim = meta_i64(meta, p + "attention.key_length", 128);
    cfg_.use_rope = meta_bool(meta, p + "rope.scaling.finetuned", false);
    if (cfg_.use_rope) {
        err = "nemotron3: RoPE attention is not supported (expected NoPE nemotron_h_moe)";
        return false;
    }
    cfg_.rope_freq_base = meta_f32(meta, p + "rope.freq_base", 10000.0f);
    cfg_.rope_dim = meta_i64(meta, p + "rope.dimension_count", cfg_.head_dim);
    cfg_.layer_kv_heads = meta_i64_array(meta, p + "attention.head_count_kv", cfg_.n_layers, 0);
    for (int64_t kv : cfg_.layer_kv_heads) {
        if (kv > 0) {
            cfg_.n_head_kv = kv;
            break;
        }
    }

    // Mamba-2 params
    cfg_.ssm_conv_kernel = meta_i64(meta, p + "ssm.conv_kernel", 4);
    cfg_.ssm_state_size = meta_i64(meta, p + "ssm.state_size", 128);
    cfg_.ssm_group_count = meta_i64(meta, p + "ssm.group_count", 8);
    cfg_.ssm_inner_size = meta_i64(meta, p + "ssm.inner_size", 4096);
    cfg_.ssm_num_heads = meta_i64(meta, p + "ssm.time_step_rank", 64);
    if (cfg_.ssm_group_count <= 0 || cfg_.ssm_conv_kernel < 2 || cfg_.ssm_state_size <= 0 ||
        cfg_.ssm_inner_size <= 0 || cfg_.ssm_num_heads <= 0 ||
        cfg_.ssm_inner_size % cfg_.ssm_num_heads != 0 ||
        cfg_.ssm_num_heads % cfg_.ssm_group_count != 0) {
        err = "nemotron3: invalid Mamba-2 dimensions (ssm.inner_size / time_step_rank / group_count / conv_kernel / state_size)";
        return false;
    }
    cfg_.ssm_head_dim = cfg_.ssm_inner_size / cfg_.ssm_num_heads;
    cfg_.ssm_conv_dim = cfg_.ssm_inner_size + 2 * cfg_.ssm_group_count * cfg_.ssm_state_size;
    cfg_.ssm_in_dim = cfg_.ssm_inner_size + cfg_.ssm_conv_dim + cfg_.ssm_num_heads;

    // MoE params
    cfg_.layer_ff = meta_i64_array(meta, p + "feed_forward_length", cfg_.n_layers, 0);
    cfg_.n_expert = meta_i64(meta, p + "expert_count", 0);
    cfg_.n_expert_used = meta_i64(meta, p + "expert_used_count", 0);
    cfg_.n_expert_shared = meta_i64(meta, p + "expert_shared_count", 0);
    cfg_.n_expert_group = meta_i64(meta, p + "expert_group_count", 1);
    cfg_.n_expert_group_used = meta_i64(meta, p + "expert_group_used_count", 1);
    cfg_.expert_ff = meta_i64(meta, p + "expert_feed_forward_length", 0);
    cfg_.shared_ff = meta_i64(meta, p + "expert_shared_feed_forward_length", 0);
    cfg_.expert_weights_norm = meta_bool(meta, p + "expert_weights_norm", true);
    cfg_.expert_weights_scale = meta_f32(meta, p + "expert_weights_scale", 1.0f);

    // Tokenizer special tokens
    cfg_.bos_token_id = (int32_t) meta_i64(meta, "tokenizer.ggml.bos_token_id", 1);
    cfg_.eos_token_id = (int32_t) meta_i64(meta, "tokenizer.ggml.eos_token_id", 11);
    cfg_.pad_token_id = (int32_t) meta_i64(meta, "tokenizer.ggml.padding_token_id", cfg_.eos_token_id);
    cfg_.add_bos_token = meta_bool(meta, "tokenizer.ggml.add_bos_token", true);

    // Infer vocab from token_embd.weight if not in metadata
    if (const auto* te = gguf_->find("token_embd.weight"); te && te->shape.size() >= 2) {
        if (cfg_.n_vocab <= 0) cfg_.n_vocab = (int64_t) te->shape[1];
    }
    if (cfg_.n_vocab <= 0) {
        err = "nemotron3: cannot determine vocab_size";
        return false;
    }

    // Global tensors
    if (!make_view(*gguf_, "token_embd.weight", token_embd_, cfg_.n_embd, cfg_.n_vocab, 1, true, err, total_bytes_))
        return false;
    if (!make_view(*gguf_, "output_norm.weight", output_norm_, cfg_.n_embd, 1, 1, true, err, total_bytes_))
        return false;
    if (!make_view(*gguf_, "output.weight", output_, cfg_.n_embd, cfg_.n_vocab, 1, false, err, total_bytes_))
        return false;
    if (!output_.valid()) output_ = token_embd_;  // tied embeddings fallback

    // Per-layer classification & weight binding
    cfg_.layer_kind.resize((size_t) cfg_.n_layers);
    cfg_.mamba_slot.assign((size_t) cfg_.n_layers, -1);
    cfg_.attn_slot.assign((size_t) cfg_.n_layers, -1);
    layers_.clear();
    layers_.resize((size_t) cfg_.n_layers);

    for (int64_t l = 0; l < cfg_.n_layers; ++l) {
        const std::string lp = "blk." + std::to_string(l) + ".";
        LayerWeights& lw = layers_[(size_t) l];

        // Classify layer: check tensors first for robustness, cross-checked with metadata arrays.
        const bool has_attn = cfg_.layer_kv_heads[(size_t) l] > 0 || gguf_->find(lp + "attn_q.weight") != nullptr;
        const bool has_moe = gguf_->find(lp + "ffn_gate_inp.weight") != nullptr;
        const bool has_mlp = !has_moe && (cfg_.layer_ff[(size_t) l] > 0 || gguf_->find(lp + "ffn_up.weight") != nullptr);
        if (has_attn) {
            const int64_t kv = cfg_.layer_kv_heads[(size_t) l] > 0 ? cfg_.layer_kv_heads[(size_t) l] : cfg_.n_head_kv;
            if (kv <= 0 || kv != cfg_.n_head_kv || cfg_.n_head <= 0 || cfg_.n_head % kv != 0 || cfg_.head_dim <= 0) {
                err = "nemotron3: invalid or inconsistent attention head counts in " + lp;
                return false;
            }
            lw.kind = LayerKind::Attention;
            cfg_.attn_slot[(size_t) l] = (int32_t) cfg_.n_attn++;
        } else if (has_moe) {
            if (cfg_.n_expert <= 0 || cfg_.n_expert_used <= 0 || cfg_.n_expert_used > cfg_.n_expert ||
                cfg_.n_expert_group <= 0 || cfg_.n_expert_group_used <= 0 ||
                cfg_.n_expert_group_used > cfg_.n_expert_group ||
                cfg_.n_expert % cfg_.n_expert_group != 0 ||
                cfg_.n_expert_used > (cfg_.n_expert / cfg_.n_expert_group) * cfg_.n_expert_group_used) {
                err = "nemotron3: invalid MoE expert / group counts in " + lp;
                return false;
            }
            lw.kind = LayerKind::Moe;
            cfg_.n_moe++;
        } else if (has_mlp) {
            lw.kind = LayerKind::DenseMlp;
            cfg_.n_mlp++;
        } else {
            lw.kind = LayerKind::Mamba;
            cfg_.mamba_slot[(size_t) l] = (int32_t) cfg_.n_mamba++;
        }
        cfg_.layer_kind[(size_t) l] = lw.kind;

        if (!make_view(*gguf_, lp + "attn_norm.weight", lw.attn_norm, cfg_.n_embd, 1, 1, true, err, total_bytes_))
            return false;

        if (lw.kind == LayerKind::Mamba) {
            if (!make_view(*gguf_, lp + "ssm_in.weight", lw.ssm_in, cfg_.n_embd, cfg_.ssm_in_dim, 1, true, err, total_bytes_) ||
                !make_view(*gguf_, lp + "ssm_conv1d.weight", lw.ssm_conv1d_w, cfg_.ssm_conv_kernel, cfg_.ssm_conv_dim, 1, true, err, total_bytes_) ||
                !make_view(*gguf_, lp + "ssm_conv1d.bias", lw.ssm_conv1d_b, cfg_.ssm_conv_dim, 1, 1, false, err, total_bytes_) ||
                !make_view(*gguf_, lp + "ssm_dt.bias", lw.ssm_dt_bias, cfg_.ssm_num_heads, 1, 1, true, err, total_bytes_) ||
                !make_view(*gguf_, lp + "ssm_a", lw.ssm_a, cfg_.ssm_num_heads, 1, 1, true, err, total_bytes_) ||
                !make_view(*gguf_, lp + "ssm_d", lw.ssm_d, cfg_.ssm_num_heads, 1, 1, true, err, total_bytes_) ||
                !make_view(*gguf_, lp + "ssm_norm.weight", lw.ssm_norm, cfg_.ssm_inner_size, 1, 1, true, err, total_bytes_) ||
                !make_view(*gguf_, lp + "ssm_out.weight", lw.ssm_out, cfg_.ssm_inner_size, cfg_.n_embd, 1, true, err, total_bytes_))
                return false;
        } else if (lw.kind == LayerKind::Moe) {
            const int64_t eff = cfg_.expert_ff > 0 ? cfg_.expert_ff : cfg_.layer_ff[(size_t) l];
            if (eff <= 0) {
                err = "nemotron3: invalid expert_feed_forward_length in " + lp;
                return false;
            }
            if (!make_view(*gguf_, lp + "ffn_gate_inp.weight", lw.ffn_gate_inp, cfg_.n_embd, cfg_.n_expert, 1, true, err, total_bytes_) ||
                !make_view(*gguf_, lp + "exp_probs_b.bias", lw.exp_probs_b, cfg_.n_expert, 1, 1, false, err, total_bytes_) ||
                !make_view(*gguf_, lp + "ffn_up_exps.weight", lw.ffn_up_exps, cfg_.n_embd, eff, cfg_.n_expert, true, err, total_bytes_) ||
                !make_view(*gguf_, lp + "ffn_down_exps.weight", lw.ffn_down_exps, eff, cfg_.n_embd, cfg_.n_expert, true, err, total_bytes_))
                return false;
            if (cfg_.n_expert_shared > 0 && cfg_.shared_ff > 0) {
                if (!make_view(*gguf_, lp + "ffn_up_shexp.weight", lw.ffn_up_shexp, cfg_.n_embd, cfg_.shared_ff, 1, true, err, total_bytes_) ||
                    !make_view(*gguf_, lp + "ffn_down_shexp.weight", lw.ffn_down_shexp, cfg_.shared_ff, cfg_.n_embd, 1, true, err, total_bytes_))
                    return false;
            }
        } else if (lw.kind == LayerKind::DenseMlp) {
            const int64_t ff = cfg_.layer_ff[(size_t) l];
            if (!make_view(*gguf_, lp + "ffn_up.weight", lw.ffn_up, cfg_.n_embd, ff, 1, true, err, total_bytes_) ||
                !make_view(*gguf_, lp + "ffn_down.weight", lw.ffn_down, ff, cfg_.n_embd, 1, true, err, total_bytes_))
                return false;
        } else {
            const int64_t kv_h = cfg_.layer_kv_heads[(size_t) l] > 0 ? cfg_.layer_kv_heads[(size_t) l] : cfg_.n_head_kv;
            if (!make_view(*gguf_, lp + "attn_q.weight", lw.attn_q, cfg_.n_embd, cfg_.n_head * cfg_.head_dim, 1, true, err, total_bytes_) ||
                !make_view(*gguf_, lp + "attn_k.weight", lw.attn_k, cfg_.n_embd, kv_h * cfg_.head_dim, 1, true, err, total_bytes_) ||
                !make_view(*gguf_, lp + "attn_v.weight", lw.attn_v, cfg_.n_embd, kv_h * cfg_.head_dim, 1, true, err, total_bytes_) ||
                !make_view(*gguf_, lp + "attn_output.weight", lw.attn_output, cfg_.n_head * cfg_.head_dim, cfg_.n_embd, 1, true, err, total_bytes_))
                return false;
        }
        // Engine reads Mamba-2 state/norm parameters and MoE router bias directly as F32.
        for (const TensorView* tv : {&lw.ssm_conv1d_w, &lw.ssm_conv1d_b, &lw.ssm_dt_bias,
                                     &lw.ssm_a, &lw.ssm_d, &lw.ssm_norm, &lw.exp_probs_b}) {
            if (tv->valid() && tv->type != strata::quant::Type::F32) {
                err = "nemotron3: expected F32 for Mamba/router state tensor in " + lp;
                return false;
            }
        }
    }

    return true;
}

std::string Nemotron3Model::info_kv() const {
    std::ostringstream oss;
    oss << "arch=nemotron3"
        << " gguf_arch=" << cfg_.arch
        << " layers=" << cfg_.n_layers
        << " mamba=" << cfg_.n_mamba
        << " moe=" << cfg_.n_moe
        << " attn=" << cfg_.n_attn
        << " hidden=" << cfg_.n_embd
        << " vocab=" << cfg_.n_vocab
        << " experts=" << cfg_.n_expert
        << " topk=" << cfg_.n_expert_used
        << " max_ctx=" << cfg_.max_context
        << " images=0"
        << " drafter=none";
    return oss.str();
}

}  // namespace strata::nemotron3
