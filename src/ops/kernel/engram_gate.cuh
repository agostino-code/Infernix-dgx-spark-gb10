#pragma once

// infernix::ops - DeepSeek-V4.1 Engram gate and update kernel (ds41_ref.py Engram.__call__).
// One block per (token t, stream s); 256 threads over the D features reduce the three sums,
// thread 0 computes the gate, then all threads write the updated stream.
// Layouts: h/out [hc*D, T] (s*D + d + hc*D*t); kv [(hc+1)*D, T] (key s*D+d, value hc*D+d,
// stride (hc+1)*D); q_weight/k_weight [D, hc] (d + D*s).

#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

__global__ void engram_gate_kernel(const __nv_bfloat16* __restrict__ h,
                                   const __nv_bfloat16* __restrict__ kv,
                                   const float* __restrict__ q_weight,
                                   const float* __restrict__ k_weight,
                                   __nv_bfloat16* __restrict__ out, int dim, int hc, float eps) {
    constexpr int kWarps = 8;  // 256 threads
    __shared__ float sh_sum[kWarps * 3];
    __shared__ float sh_gate;
    const int t = static_cast<int>(blockIdx.x);
    const int s = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    const __nv_bfloat16* hs = h + static_cast<std::int64_t>(s) * dim +
                              static_cast<std::int64_t>(hc) * dim * t;
    const __nv_bfloat16* ks = kv + static_cast<std::int64_t>(s) * dim +
                              static_cast<std::int64_t>(hc + 1) * dim * t;
    const __nv_bfloat16* vs = kv + static_cast<std::int64_t>(hc) * dim +
                              static_cast<std::int64_t>(hc + 1) * dim * t;

    float sum_h2 = 0.0f, sum_k2 = 0.0f, sum_dot = 0.0f;
    for (int d = tid; d < dim; d += nthreads) {
        const float hv = __bfloat162float(hs[d]);
        const float kvv = __bfloat162float(ks[d]);
        const float w = q_weight[d + static_cast<std::int64_t>(dim) * s] *
                        k_weight[d + static_cast<std::int64_t>(dim) * s];
        sum_h2 += hv * hv;
        sum_k2 += kvv * kvv;
        sum_dot += hv * w * kvv;
    }
    const int lane = tid & 31, warp = tid >> 5;
    sum_h2 = warp_reduce_sum(sum_h2);
    sum_k2 = warp_reduce_sum(sum_k2);
    sum_dot = warp_reduce_sum(sum_dot);
    if (lane == 0) {
        sh_sum[warp] = sum_h2;
        sh_sum[kWarps + warp] = sum_k2;
        sh_sum[2 * kWarps + warp] = sum_dot;
    }
    __syncthreads();
    if (tid == 0) {
        float th2 = 0.0f, tk2 = 0.0f, td = 0.0f;
        for (int w = 0; w < kWarps; ++w) {
            th2 += sh_sum[w];
            tk2 += sh_sum[kWarps + w];
            td += sh_sum[2 * kWarps + w];
        }
        const float fdim = static_cast<float>(dim);
        const float rstd = rsqrtf(th2 / fdim + eps) * rsqrtf(tk2 / fdim + eps);
        const float dot = td * rstd * rsqrtf(fdim);
        const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        const float signed_mag = copysignf(mag, dot);
        sh_gate = 1.0f / (1.0f + expf(-signed_mag));
    }
    __syncthreads();
    const float gate = sh_gate;
    for (int d = tid; d < dim; d += nthreads) {
        const float hv = __bfloat162float(hs[d]);
        const float vv = __bfloat162float(vs[d]);
        out[static_cast<std::int64_t>(s) * dim + d + static_cast<std::int64_t>(hc) * dim * t] =
            __float2bfloat16_rn(hv + gate * vv);
    }
}

}  // namespace infernix::ops
