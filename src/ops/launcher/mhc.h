#pragma once

// infernix::ops::detail - private launch prototypes for the mHC (multi-head hyper-connection)
// mixing Ops (DeepSeek-V4.1; DeepInfer v4_modules/mhc_ops.py, TileKernels mhc/).

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

// residual BF16 [S*H, T], fn FP32 [24, S*H], scale FP32 [3], base FP32 [24];
// pre, post FP32 [S, T]; comb FP32 [S*S, T] (Sinkhorn-normalised).
void mhc_mixes_launch(const Tensor& residual, const Tensor& fn, const Tensor& scale,
                      const Tensor& base, Tensor& pre, Tensor& post, Tensor& comb,
                      const Tensor& partial, std::uint32_t streams, float norm_eps, float pre_eps,
                      float post_mult, std::uint32_t sinkhorn_iters, float sinkhorn_eps,
                      std::int32_t multiprocessor_count, cudaStream_t stream);

void mhc_pre_apply_launch(const Tensor& residual, const Tensor& pre, Tensor& out,
                          std::uint32_t streams, std::int32_t multiprocessor_count,
                          cudaStream_t stream);

void mhc_post_launch(const Tensor& f, const Tensor& residual, const Tensor& post,
                     const Tensor& comb, Tensor& out, std::uint32_t streams,
                     std::int32_t multiprocessor_count, cudaStream_t stream);

}  // namespace infernix::ops::detail
