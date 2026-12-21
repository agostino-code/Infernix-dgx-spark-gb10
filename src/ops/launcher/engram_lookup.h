#pragma once

// infernix::ops::detail - private launch prototype for the DeepSeek-V4.1 Engram table-row
// decode Op (ds41_ref.py Engram.rows).

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void engram_lookup_launch(const Tensor& ids, const Tensor& codes, const Tensor& scales,
                          Tensor& out, std::int32_t multiprocessor_count, cudaStream_t stream);

}  // namespace infernix::ops::detail
