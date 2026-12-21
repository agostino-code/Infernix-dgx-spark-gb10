#pragma once

// infernix::ops::detail - private launch prototype for the DeepSeek-V4.1 routed-experts VQ Op
// (ds41_ref.py Layer.moe). `h` and `partial` are the caller-provided scratch tensors
// ([pairs * 2304] BF16 and [pairs * 5120] FP32, pairs = T * topk).

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void moe_experts_vq_launch(const Tensor& xq, const Tensor& idx, const Tensor& wt,
                           const Weight& blob, Tensor& out, const Tensor& h, const Tensor& partial,
                           std::int32_t topk, float swiglu_limit, std::int32_t multiprocessor_count,
                           cudaStream_t stream);

}  // namespace infernix::ops::detail
