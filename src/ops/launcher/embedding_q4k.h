#pragma once

// infernix::ops::detail - private launch prototype for the DeepSeek-V4.1 Q4_K token-embedding Op.

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void embedding_q4k_launch(const Tensor& ids, const Weight& table, Tensor& out,
                          std::int32_t multiprocessor_count, cudaStream_t stream);

}  // namespace infernix::ops::detail
