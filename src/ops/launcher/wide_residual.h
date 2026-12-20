#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace infernix::ops::detail {

void wide_residual_read_launch(const Tensor& streams, const Tensor& read_logit, const Tensor& weight,
                               float eps, std::int32_t streams_count, Tensor& out,
                               cudaStream_t stream);

void wide_residual_write_launch(const Tensor& streams, const Tensor& update, const Tensor& write_logit,
                                const Tensor& retention_logit, float max_forget,
                                std::int32_t streams_count, Tensor& out, cudaStream_t stream);

void wide_residual_write_read_launch(const Tensor& streams, const Tensor& update,
                                     const Tensor& write_logit, const Tensor& retention_logit,
                                     float max_forget, const Tensor& read_logit,
                                     const Tensor& weight, float eps, std::int32_t streams_count,
                                     Tensor& streams_out, Tensor& read_out, cudaStream_t stream);

} // namespace infernix::ops::detail
