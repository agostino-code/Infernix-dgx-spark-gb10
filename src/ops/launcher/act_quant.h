#pragma once

// infernix::ops::detail - private launch prototype for the DeepSeek-V4.1 MX8 activation
// quantization Op (ds41_ref.py `act_quant`).

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void act_quant_launch(const Tensor& x, Tensor& out, std::int32_t block,
                      std::int32_t multiprocessor_count, cudaStream_t stream);

}  // namespace infernix::ops::detail
