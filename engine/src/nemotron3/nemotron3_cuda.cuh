// engine/src/nemotron3/nemotron3_cuda.cuh - Opt-in CUDA backend interface for strata-nemotron3.
#pragma once

#include "nemotron3_model.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace strata::nemotron3 {

struct CudaContext;

CudaContext* cuda_create(const Nemotron3Model* model, int64_t max_ctx, int device,
                         int64_t layer_begin, int64_t layer_end, bool load_head, bool fast, std::string& err);
inline CudaContext* cuda_create(const Nemotron3Model* model, int64_t max_ctx, int device,
                                int64_t layer_begin, int64_t layer_end, bool load_head, std::string& err) {
    return cuda_create(model, max_ctx, device, layer_begin, layer_end, load_head, false, err);
}
inline CudaContext* cuda_create(const Nemotron3Model* model, int64_t max_ctx, int device, std::string& err) {
    return cuda_create(model, max_ctx, device, 0, -1, true, false, err);
}
void cuda_destroy(CudaContext* ctx);
void cuda_reset(CudaContext* ctx);

/// Forward a single token through [layer_begin, layer_end) on GPU (single-node full path).
bool cuda_forward_token(CudaContext* ctx, int32_t token_id, int64_t pos, bool compute_logits,
                        float* host_logits, std::string& err);

/// Fast greedy single-token forward on GPU: computes head + GPU argmax (returns -1 on non-finite logits).
bool cuda_forward_token_argmax(CudaContext* ctx, int32_t token_id, int64_t pos, int32_t& out_token, std::string& err);

/// Forward count hidden-state rows host_h[count * n_embd] in-place through [layer_begin, layer_end) on GPU.
/// If compute_logits is true and load_head was enabled, computes output_norm + output for the last row into host_logits.
bool cuda_forward_hidden(CudaContext* ctx, float* host_h, int64_t pos0, int64_t count,
                         bool compute_logits, float* host_logits, std::string& err);

/// Run output_norm + output head on GPU for a single hidden vector host_h[n_embd], writing host_logits[n_vocab].
bool cuda_compute_head(CudaContext* ctx, const float* host_h, float* host_logits, std::string& err);

/// Fast greedy decode: run output_norm + output head + GPU argmax, returning only the 4-byte winning token ID.
bool cuda_compute_head_argmax(CudaContext* ctx, const float* host_h, int32_t& out_token, std::string& err);

/// Snapshot / restore GPU Mamba-2 conv and SSM states for lossless multi-turn prefix reuse.
bool cuda_snapshot(const CudaContext* ctx, std::vector<float>& conv_out, std::vector<float>& ssm_out);
bool cuda_restore(CudaContext* ctx, const std::vector<float>& conv_in, const std::vector<float>& ssm_in);

}  // namespace strata::nemotron3
