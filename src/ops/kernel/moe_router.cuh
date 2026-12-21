#pragma once

// infernix::ops - DeepSeek-V4.1 MoE router kernels (ds41_ref.py Layer.moe).
// Two kernels: the first computes the FP32 router logits and sqrt-softplus scores with one warp
// per expert row (coalesced bf16x2 loads along the K dimension), the second selects the top-k
// per token from the published scores (ties to the lower expert id) and normalises the weights.
// Layouts: x BF16 [K, T] (k + K*t); gate BF16 [K, N] (k + K*n, row n contiguous); bias FP32 [N];
// idx I32 [topk, T]; wt FP32 [topk, T]; scores FP32 [N, T] (n + N*t), the kernel's scratch.

#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <climits>
#include <cmath>
#include <cstdint>

namespace infernix::ops {

// Torch's softplus: log1p(exp(z)) below the threshold 20, z above.
__device__ __forceinline__ float moe_softplus(float z) {
    return z > 20.0f ? z : log1pf(expf(z));
}

// One warp per expert row: the FP32 logit, the score sqrt(softplus(logit)). grid =
// (ceil(experts / warps), columns); block = warps * 32 threads (warps = 32).
__global__ void moe_router_scores_kernel(const __nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ gate,
                                         float* __restrict__ scores, int k, int experts,
                                         int columns) {
    constexpr int kWarps = 32;
    const int t = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int n = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (t >= columns || n >= experts) return;
    const __nv_bfloat16* g_row = gate + static_cast<std::int64_t>(n) * k;
    const __nv_bfloat16* x_col = x + static_cast<std::int64_t>(t) * k;
    float acc = 0.0f;
    const int words = k >> 1;
    for (int i = lane; i < words; i += 32) {
        const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(g_row + 2 * i);
        const __nv_bfloat162 xv = *reinterpret_cast<const __nv_bfloat162*>(x_col + 2 * i);
        const float2 gf = __bfloat1622float2(gv);
        const float2 xf = __bfloat1622float2(xv);
        acc += gf.x * xf.x + gf.y * xf.y;
    }
    if ((k & 1) != 0 && lane == 0) {
        acc += __bfloat162float(g_row[k - 1]) * __bfloat162float(x_col[k - 1]);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        scores[static_cast<std::int64_t>(t) * experts + n] = sqrtf(moe_softplus(acc));
    }
}

// The top-k selection per token over the published scores: one block of `experts` threads, thread
// n owns expert n; the block repeats an arg-max over the selectors (ties to the lower expert id,
// descending selector order) for `topk` picks, then normalises the scores.
__global__ void moe_router_topk_kernel(const float* __restrict__ scores,
                                       const float* __restrict__ bias, std::int32_t* __restrict__ idx_out,
                                       float* __restrict__ wt_out, int experts, int columns,
                                       int topk, float route_scale) {
    extern __shared__ float sc_sh[];  // [experts]
    __shared__ float warp_v[kWarpSize];
    __shared__ int warp_p[kWarpSize];
    __shared__ float win_v;
    __shared__ int win_p;

    const int t = static_cast<int>(blockIdx.x);
    const int n = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    if (t >= columns) return;

    if (n < experts) {
        sc_sh[n] = scores[static_cast<std::int64_t>(t) * experts + n];
    }
    __syncthreads();

    float prev = INFINITY;
    int prev_n = -1;
    const int warps = bdim / kWarpSize;
    for (int j = 0; j < topk; ++j) {
        float best_v = -INFINITY;
        int best_n = INT_MAX;
        if (n < experts) {
            const float sel = sc_sh[n] + bias[n];
            const bool elig = (sel < prev) || (sel == prev && n > prev_n);
            if (elig) {
                best_v = sel;
                best_n = n;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            const int op = __shfl_down_sync(0xFFFFFFFFu, best_n, off);
            if (ov > best_v || (ov == best_v && op < best_n)) {
                best_v = ov;
                best_n = op;
            }
        }
        const int lane = n & 31, warp = n >> 5;
        if (lane == 0) {
            warp_v[warp] = best_v;
            warp_p[warp] = best_n;
        }
        __syncthreads();
        if (n == 0) {
            float v = warp_v[0];
            int p = warp_p[0];
            for (int w = 1; w < warps; ++w)
                if (warp_v[w] > v || (warp_v[w] == v && warp_p[w] < p)) {
                    v = warp_v[w];
                    p = warp_p[w];
                }
            win_v = v;
            win_p = p;
        }
        __syncthreads();
        prev = win_v;
        prev_n = win_p;
        if (n == 0) idx_out[j + topk * t] = prev_n;
        __syncthreads();
    }

    if (n == 0) {
        float sum = 0.0f;
        for (int j = 0; j < topk; ++j) sum += sc_sh[idx_out[j + topk * t]];
        const float denom = sum + 1e-20f;
        for (int j = 0; j < topk; ++j)
            wt_out[j + topk * t] = sc_sh[idx_out[j + topk * t]] / denom * route_scale;
    }
}

}  // namespace infernix::ops
