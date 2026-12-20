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

// Tiled indexer scores kernel: stages q[heads, head_dim] and scaled BF16-rounded wts[heads] in
// dynamic SMEM per CTA and streams k with uint4 (8 BF16 elements) loads.
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
    indexer_scores_tiled_kernel(const __nv_bfloat16* __restrict__ q,
                                const __nv_bfloat16* __restrict__ k,
                                const __nv_bfloat16* __restrict__ wts, float wts_scale,
                                float* __restrict__ out, std::int32_t head_dim,
                                std::int32_t heads, std::int32_t n, std::int32_t columns) {
    extern __shared__ __nv_bfloat16 smem_raw[];
    __nv_bfloat16* s_q = smem_raw;
    float* s_w = reinterpret_cast<float*>(s_q + static_cast<std::int64_t>(heads) * head_dim);

    const std::int32_t t   = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
    if (t >= columns) return;

    const std::int32_t q_u4 = (heads * head_dim) >> 3;
    const uint4* q_src =
        reinterpret_cast<const uint4*>(q + static_cast<std::int64_t>(t) * heads * head_dim);
    uint4* q_dst = reinterpret_cast<uint4*>(s_q);
    for (std::int32_t i = tid; i < q_u4; i += kThreads) {
        q_dst[i] = q_src[i];
    }
    for (std::int32_t h = tid; h < heads; h += kThreads) {
        s_w[h] = __bfloat162float(
            __float2bfloat16_rn(__bfloat162float(wts[h + heads * t]) * wts_scale));
    }
    __syncthreads();

    const std::int32_t d = static_cast<std::int32_t>(blockIdx.x) * kThreads + tid;
    if (d >= n) return;
    const uint4* kd = reinterpret_cast<const uint4*>(k + static_cast<std::int64_t>(d) * head_dim);
    const std::int32_t dim_u4 = head_dim >> 3;

    float acc = 0.0F;
    for (std::int32_t h = 0; h < heads; ++h) {
        const uint4* qh = reinterpret_cast<const uint4*>(s_q + static_cast<std::int64_t>(h) * head_dim);
        float dot = 0.0F;
        for (std::int32_t i = 0; i < dim_u4; ++i) {
            const uint4 qv = qh[i];
            const uint4 kv = kd[i];
            const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fq = __bfloat1622float2(q2[j]);
                const float2 fk = __bfloat1622float2(k2[j]);
                dot = fmaf(fq.x, fk.x, dot);
                dot = fmaf(fq.y, fk.y, dot);
            }
        }
        acc = fmaf(fmaxf(dot, 0.0F), s_w[h], acc);
    }
    out[static_cast<std::int64_t>(d) + static_cast<std::int64_t>(n) * t] = acc;
}

}  // namespace infernix::ops
