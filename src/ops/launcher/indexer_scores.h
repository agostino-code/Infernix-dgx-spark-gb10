#pragma once

// infernix::ops::detail - private launch prototype for the DeepSeek-V4.1 indexer scores Op
// (ds41_ref.py Layer.indexer).

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void indexer_scores_launch(const Tensor& q, const Tensor& k, const Tensor& wts, Tensor& out,
                           std::int32_t heads, std::int32_t head_dim, float wts_scale,
                           std::int32_t multiprocessor_count, cudaStream_t stream,
                           const Tensor* k_scales = nullptr);

}  // namespace infernix::ops::detail
