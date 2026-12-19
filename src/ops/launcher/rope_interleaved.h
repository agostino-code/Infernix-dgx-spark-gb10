#pragma once

// infernix::ops::detail - private launch prototype for the DeepSeek-V4.1 interleaved RoPE Op
// (ds41_ref.py freqs_cis + rope_).

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void rope_interleaved_launch(const Tensor& positions, Tensor& x, std::int32_t head_dim,
                             std::int32_t heads, std::int32_t rotary_dim, float theta,
                             float factor, std::int32_t original_max_positions, float beta_fast,
                             float beta_slow, bool inverse, std::int32_t multiprocessor_count,
                             cudaStream_t stream);

}  // namespace infernix::ops::detail
