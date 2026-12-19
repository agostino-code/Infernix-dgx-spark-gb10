#pragma once

// infernix::ops::detail - private launch prototype for the DeepSeek-V4.1 FP4 activation
// quantize/dequantize Op (ds41_ref.py fp4_quant).

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void fp4_quant_launch(const Tensor& x, Tensor& out, std::int32_t block, bool e4m3_scale,
                      std::int32_t multiprocessor_count, cudaStream_t stream);

}  // namespace infernix::ops::detail
