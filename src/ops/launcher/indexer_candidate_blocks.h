#pragma once

// infernix::ops::detail - private launch prototype for the DeepSeek-V4.1 indexer candidate-block
// selection Op (ds41_ref.py select_candidate_blocks).

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void indexer_candidate_blocks_launch(const Tensor& scores, const Tensor& lens, Tensor& out,
                                     std::int32_t topk_blocks, std::int32_t block_size,
                                     std::int32_t multiprocessor_count, cudaStream_t stream);

}  // namespace infernix::ops::detail
