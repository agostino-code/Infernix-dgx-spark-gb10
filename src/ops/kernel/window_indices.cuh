#pragma once

// infernix::ops - DeepSeek-V4.1 sliding-window index generation (ds41_ref.py window_idxs):
// out[j, t] = (p - window + 1 + j >= 0) ? p - window + 1 + j : -1. Layout: out [window, T]
// (j + window*t); positions I32 [T].

#include <cstdint>

namespace infernix::ops {

__global__ void window_indices_kernel(const std::int32_t* __restrict__ positions,
                                      std::int32_t* __restrict__ out, std::int32_t window,
                                      std::int32_t columns) {
    const int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (j >= window || t >= columns) return;
    const int p = positions[t];
    const int v = p - window + 1 + j;
    out[static_cast<std::int64_t>(j) + static_cast<std::int64_t>(window) * t] = v >= 0 ? v : -1;
}

}  // namespace infernix::ops
