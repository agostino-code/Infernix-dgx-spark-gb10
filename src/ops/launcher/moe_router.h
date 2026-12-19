#pragma once

// infernix::ops::detail - private launch prototype for the DeepSeek-V4.1 MoE router Op.
// `scores` is the caller-provided scratch [N, T] FP32 (the logits' sqrt-softplus scores).

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void moe_router_launch(const Tensor& x, const Tensor& gate, const Tensor& bias, Tensor& idx,
                       Tensor& wt, const Tensor& scores, std::int32_t experts, std::int32_t topk,
                       float route_scale, std::int32_t multiprocessor_count, cudaStream_t stream);

}  // namespace infernix::ops::detail
