#pragma once

// infernix::ops::detail - private launch prototype for the DeepSeek-V4.1 mHC stream mean Op
// (the DSpark capture; ds4-dfm-rs ds4_ds41_draft.inc `v41_layer`).

#include "core/tensor.h"

#include <cstdint>
#include <cuda_runtime.h>

namespace infernix::ops::detail {

void hc_mean_launch(const Tensor& residual, Tensor& out, std::int32_t hidden, std::int32_t columns,
                    std::int32_t multiprocessor_count, cudaStream_t stream);

}  // namespace infernix::ops::detail
