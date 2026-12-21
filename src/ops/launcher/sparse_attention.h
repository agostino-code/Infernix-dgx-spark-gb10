#pragma once

// infernix::ops::detail - private launch prototype for the DeepSeek-V4.1 sparse MLA attention Op
// (ds41_ref.py sparse_attn).

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void sparse_attention_launch(const Tensor& q, const Tensor& kv, const Tensor& sink,
                             const Tensor& idxs, Tensor& out, float scale,
                             std::int32_t multiprocessor_count, cudaStream_t stream);

}  // namespace infernix::ops::detail
