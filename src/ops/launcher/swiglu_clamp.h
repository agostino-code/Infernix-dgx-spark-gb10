#pragma once

// infernix::ops::detail - private launch prototype for the DeepSeek-V4.1 clamped SwiGLU Op
// (ds41_ref.py Layer.moe).

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void swiglu_clamp_launch(const Tensor& gate, const Tensor& up, Tensor& out, float limit,
                         std::int32_t multiprocessor_count, cudaStream_t stream);

}  // namespace infernix::ops::detail
