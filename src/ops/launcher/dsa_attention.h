#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void dsa_attention_launch(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor* idx,
                          std::int32_t start_position, Tensor& out, float scale,
                          cudaStream_t stream, WorkspaceArena* workspace);
void fill_causal_lens_launch(Tensor& lens, std::int32_t start_value, cudaStream_t stream);

} // namespace infernix::ops::detail
