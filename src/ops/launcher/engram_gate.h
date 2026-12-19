#pragma once

// infernix::ops::detail - private launch prototype for the DeepSeek-V4.1 Engram gate Op
// (ds41_ref.py Engram.__call__).

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void engram_gate_launch(const Tensor& h, const Tensor& kv, const Tensor& q_weight,
                        const Tensor& k_weight, Tensor& out, std::int32_t hc, std::int32_t dim,
                        float eps, std::int32_t multiprocessor_count, cudaStream_t stream);

}  // namespace infernix::ops::detail
