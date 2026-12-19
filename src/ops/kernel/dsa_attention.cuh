#pragma once

// infernix::ops - NemoChonk DSA sparse MQA attention kernel (K and V are separate tensors).

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

template <int kThreads>
__global__ void dsa_attention_kernel(const __nv_bfloat16* __restrict__ q,
                                     const __nv_bfloat16* __restrict__ k,
                                     const __nv_bfloat16* __restrict__ v,
                                     const std::int32_t* __restrict__ idx,
                                     __nv_bfloat16* __restrict__ out, std::int32_t d,
                                     std::int32_t heads, std::int32_t tokens, std::int32_t n,
                                     std::int32_t topk, float scale) {
    extern __shared__ float scores[];
    __shared__ float scratch[32];
    const std::int32_t t = blockIdx.x;
    const std::int32_t h = blockIdx.y;
    const std::int32_t* ids = idx + static_cast<std::int64_t>(t) * topk;
    const __nv_bfloat16* qp = q + static_cast<std::int64_t>(h) * d + static_cast<std::int64_t>(t) * heads * d;

    // Pass 1: scores.
    for (std::int32_t j = threadIdx.x; j < topk; j += kThreads) {
        const std::int32_t id = ids[j];
        if (id < 0 || id >= n) {
            scores[j] = -3.402823e38F;
            continue;
        }
        float acc = 0.0F;
        const __nv_bfloat16* kp = k + static_cast<std::int64_t>(id) * d;
        for (std::int32_t i = 0; i < d; ++i) {
            acc = fmaf(__bfloat162float(qp[i]), __bfloat162float(kp[i]), acc);
        }
        scores[j] = scale * acc;
    }
    __syncthreads();
    // Block max.
    float local = -3.402823e38F;
    for (std::int32_t j = threadIdx.x; j < topk; j += kThreads) local = fmaxf(local, scores[j]);
    for (int offset = 16; offset > 0; offset >>= 1) local = fmaxf(local, __shfl_down_sync(0xFFFFFFFFU, local, offset));
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -3.402823e38F;
        for (int w = 0; w < kThreads / 32; ++w) m = fmaxf(m, scratch[w]);
        scratch[0] = m;
    }
    __syncthreads();
    const float m = scratch[0];

    // Pass 2: probabilities and their sum.
    float local_sum = 0.0F;
    for (std::int32_t j = threadIdx.x; j < topk; j += kThreads) {
        const float s = scores[j];
        const float p = s > -3.0e38F ? expf(s - m) : 0.0F;
        scores[j] = p;
        local_sum += p;
    }
    for (int offset = 16; offset > 0; offset >>= 1) local_sum += __shfl_down_sync(0xFFFFFFFFU, local_sum, offset);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = local_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0F;
        for (int w = 0; w < kThreads / 32; ++w) total += scratch[w];
        scratch[0] = total;
    }
    __syncthreads();
    const float l = scratch[0];
    const float inv = l > 0.0F ? 1.0F / l : 0.0F;

    // Pass 3: weighted V sum.
    __nv_bfloat16* op = out + static_cast<std::int64_t>(h) * d + static_cast<std::int64_t>(t) * heads * d;
    for (std::int32_t i = threadIdx.x; i < d; i += kThreads) {
        float acc = 0.0F;
        for (std::int32_t j = 0; j < topk; ++j) {
            const std::int32_t id = ids[j];
            if (id < 0 || id >= n) continue;
            const float p = scores[j];
            if (p == 0.0F) continue;
            acc = fmaf(p, __bfloat162float(v[static_cast<std::int64_t>(id) * d + i]), acc);
        }
        op[i] = __float2bfloat16_rn(acc * inv);
    }
}

} // namespace infernix::ops
