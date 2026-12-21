// engine/src/nemotron3/nemotron3_cuda.cuh - Opt-in CUDA backend interface for strata-nemotron3.
#pragma once

#include "nemotron3_model.hpp"
#include <cstdint>
#include <string>

namespace strata::nemotron3 {

struct CudaContext;

CudaContext* cuda_create(const Nemotron3Model* model, int64_t max_ctx, int device, std::string& err);
void cuda_destroy(CudaContext* ctx);
void cuda_reset(CudaContext* ctx);
bool cuda_forward_token(CudaContext* ctx, int32_t token_id, int64_t pos, bool compute_logits,
                        float* host_logits, std::string& err);

}  // namespace strata::nemotron3
