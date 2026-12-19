#pragma once

// infernix::ops::detail - private launch prototype for the DeepSeek-V4.1 sliding-window index
// generation Op (ds41_ref.py window_idxs).

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void window_indices_launch(const Tensor& positions, Tensor& out, std::int32_t window,
                           std::int32_t multiprocessor_count, cudaStream_t stream);

}  // namespace infernix::ops::detail
