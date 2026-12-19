#pragma once

// infernix::ops::detail - private launch prototype for the DeepSeek-V4.1 Engram n-gram hash Op
// (ds41_ref.py EngramHash.__call__).

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void engram_hash_launch(const Tensor& ids, const Tensor& token_map, const Tensor& multipliers,
                        const Tensor& primes, const Tensor& offsets, Tensor& out, std::int32_t layer,
                        std::int32_t orders, std::int32_t heads, std::int32_t layers,
                        std::int64_t pad, std::int32_t multiprocessor_count, cudaStream_t stream);

}  // namespace infernix::ops::detail
