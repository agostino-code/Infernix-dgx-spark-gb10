#pragma once

// infernix::ops - DeepSeek-V4.1 indexer scores kernel (ds41_ref.py Layer.indexer):
// score[d, t] = sum_h relu(dot(q[:, h, t], k[:, d])) * wts[h, t].
// Layouts: q [head_dim, heads, T] (i + head_dim*(h + heads*t)); k [head_dim, n] (i + head_dim*d);
// wts [heads, T] (h + heads*t); out FP32 [n, T] (d + n*t).

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

__global__ void indexer_scores_kernel(const __nv_bfloat16* __restrict__ q,
                                      const __nv_bfloat16* __restrict__ k,
                                      const __nv_bfloat16* __restrict__ wts, float wts_scale,
                                      float* __restrict__ out, std::int32_t head_dim,
                                      std::int32_t heads, std::int32_t n, std::int32_t columns) {
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (d >= n || t >= columns) return;
    const __nv_bfloat16* kd = k + static_cast<std::int64_t>(d) * head_dim;
    float acc = 0.0f;
    for (int h = 0; h < heads; ++h) {
        const __nv_bfloat16* qh =
            q + static_cast<std::int64_t>(h) * head_dim + static_cast<std::int64_t>(t) * heads * head_dim;
        float dot = 0.0f;
        for (int i = 0; i < head_dim; ++i)
            dot += __bfloat162float(qh[i]) * __bfloat162float(kd[i]);
        const float w = __bfloat162float(__float2bfloat16_rn(__bfloat162float(wts[h + heads * t]) * wts_scale));
        acc += fmaxf(dot, 0.0f) * w;
    }
    out[static_cast<std::int64_t>(d) + static_cast<std::int64_t>(n) * t] = acc;
}

}  // namespace infernix::ops
