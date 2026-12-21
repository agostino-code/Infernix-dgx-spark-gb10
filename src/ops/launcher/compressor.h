#pragma once

// infernix::ops::detail - private launch prototype for the DeepSeek-V4.1 compressed-KV compressor
// Op. `scratch` is the caller-provided [columns, 512, 2 * ratio] FP32 projections buffer.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void compressor_launch(const Tensor& x, const Tensor& wkv, const Tensor* wgate, const Tensor& norm,
                       const Tensor& scratch, Tensor& out, std::int32_t ratio, float eps,
                       std::int32_t multiprocessor_count, cudaStream_t stream);

}  // namespace infernix::ops::detail
