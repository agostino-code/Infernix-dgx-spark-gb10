#pragma once

// Implements: include/infernix/ops/hc_mean.h
// One thread per (d, t) output element: the sum over the 4 streams of the BF16 residual rows,
// exactly (the sum of four BF16 values fits binary32) times 1/4, stored as FP32.

#include "core/pdl.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

__device__ __forceinline__ float hc_mean_sum4(const __nv_bfloat16* x, std::int32_t hidden, std::int32_t d,
                                              std::int64_t width) {
    return __bfloat162float(x[d]) + __bfloat162float(x[hidden + d]) +
           __bfloat162float(x[2 * hidden + d]) + __bfloat162float(x[3 * hidden + d]);
}

__launch_bounds__(256) __global__ void hc_mean_kernel(const __nv_bfloat16* __restrict__ residual,
                                                      float* __restrict__ out,
                                                      std::int32_t hidden, std::int64_t numel) {
    pdl::enter();
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= numel) { return; }
    const std::int32_t d = static_cast<std::int32_t>(i % hidden);
    const std::int64_t t = i / hidden;
    const std::int64_t width = static_cast<std::int64_t>(hidden) * 4;
    const __nv_bfloat16* x = residual + t * width;
    out[i] = hc_mean_sum4(x, hidden, d, width) * 0.25F;
}

}  // namespace infernix::ops
