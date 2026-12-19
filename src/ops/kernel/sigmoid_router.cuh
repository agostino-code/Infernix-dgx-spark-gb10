#pragma once

// infernix::ops - NemoChonk sigmoid router kernel.

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

// One block per token column; blockDim.x threads cover the experts. Selection on thread 0.
__global__ void sigmoid_router_kernel(const __nv_bfloat16* __restrict__ x,
                                      const __nv_bfloat16* __restrict__ gate,
                                      const float* __restrict__ bias, float* __restrict__ scores,
                                      std::int32_t* __restrict__ idx, float* __restrict__ wt,
                                      std::int32_t k, std::int32_t experts,
                                      std::int32_t topk, float route_scale) {
    __shared__ float selector[512];
    const std::int32_t t = blockIdx.x;
    for (std::int32_t e = threadIdx.x; e < experts; e += blockDim.x) {
        float acc = 0.0F;
        const __nv_bfloat16* row = gate + static_cast<std::int64_t>(e) * k;
        for (std::int32_t i = 0; i < k; ++i) {
            acc = fmaf(__bfloat162float(row[i]),
                       __bfloat162float(x[i + static_cast<std::int64_t>(t) * k]), acc);
        }
        const float sc = 1.0F / (1.0F + expf(-acc));
        scores[e + static_cast<std::int64_t>(t) * experts] = sc;
        selector[e] = sc + bias[e];
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    std::int32_t* dst_idx = idx + static_cast<std::int64_t>(t) * topk;
    float* dst_wt = wt + static_cast<std::int64_t>(t) * topk;
    float sum = 0.0F;
    for (std::int32_t j = 0; j < topk; ++j) {
        std::int32_t best = -1;
        float best_selector = -3.402823e38F;
        for (std::int32_t e = 0; e < experts; ++e) {
            if (selector[e] > best_selector) {
                best_selector = selector[e];
                best = e;
            }
        }
        // Consume the entry so the next iteration picks the next best (ties: lower id first).
        if (best >= 0) {
            std::int32_t* slot = reinterpret_cast<std::int32_t*>(&selector[best]);
            slot[0] = -0x7F000000; // below any finite + bias selector
        }
        const float sc = best >= 0 ? scores[best + static_cast<std::int64_t>(t) * experts] : 0.0F;
        dst_idx[j] = best;
        dst_wt[j] = sc;
        sum += sc;
    }
    const float inv = sum > 0.0F ? route_scale / sum : 0.0F;
    for (std::int32_t j = 0; j < topk; ++j) dst_wt[j] *= inv;
}

} // namespace infernix::ops
