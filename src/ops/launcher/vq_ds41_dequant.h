#pragma once

// infernix::ops::detail - private launch prototype for the DeepSeek-V4.1 DQVL v3 expert-matrix
// decode Op (tools/artifact/codecs/vq_ds41.py, ds41_vq_format.py).

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void vq_ds41_dequant_launch(const Weight& blob, Tensor& out, std::int32_t expert,
                            std::int32_t matrix, std::int32_t experts, std::int32_t rows,
                            std::int32_t cols, std::int32_t multiprocessor_count,
                            cudaStream_t stream);

}  // namespace infernix::ops::detail
