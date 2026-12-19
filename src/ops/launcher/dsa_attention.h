#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void dsa_attention_launch(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& idx,
                          Tensor& out, float scale, cudaStream_t stream);

} // namespace infernix::ops::detail
