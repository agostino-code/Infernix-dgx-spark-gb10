#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void dsa_attention_launch(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor* idx,
                          std::int32_t start_position, Tensor& out, float scale,
                          cudaStream_t stream, WorkspaceArena* workspace,
                          const Tensor* k_scales = nullptr, const Tensor* v_scales = nullptr);
void dsa_quantize_fp8_rows_launch(const Tensor& src_bf16, Tensor& dst_fp8, Tensor& dst_scales,
                                  cudaStream_t stream);
void fill_causal_lens_launch(Tensor& lens, std::int32_t start_value, cudaStream_t stream);

} // namespace infernix::ops::detail
