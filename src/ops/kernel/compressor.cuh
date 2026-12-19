#pragma once

// infernix::ops - DeepSeek-V4.1 compressed-KV compressor kernels (ds41_ref.py Layer.compressor).
// Two kernels: the first computes each feature's FP32 projections (wkv and wgate dots over K)
// with one warp per feature row (coalesced bf16x2 loads along K), the second combines the
// projections per group (ratio 1: z = kv; ratio 2: the per-feature softmax over the pair), reduces
// the mean square over the 512 features and writes the BF16 output.
// Layout: x [K, s] (k + K*t), w [K, 512] (k + K*d), out [512, T] (d + 512*g), scratch
// [T, 512, 2 * ratio] (the projections: kv[ratio], sc[ratio], per feature per group).

#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

namespace compressor_detail {

// One warp's dot of rows a and b over K (bf16x2 loads, then the warp tree).
__device__ __forceinline__ float warp_dot(const __nv_bfloat16* a, const __nv_bfloat16* b, int k) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    float acc = 0.0f;
    const int words = k >> 1;
    for (int i = lane; i < words; i += 32) {
        const __nv_bfloat162 av = *reinterpret_cast<const __nv_bfloat162*>(a + 2 * i);
        const __nv_bfloat162 bv = *reinterpret_cast<const __nv_bfloat162*>(b + 2 * i);
        const float2 af = __bfloat1622float2(av);
        const float2 bf = __bfloat1622float2(bv);
        acc += af.x * bf.x + af.y * bf.y;
    }
    if ((k & 1) != 0 && lane == 0) {
        acc += __bfloat162float(a[k - 1]) * __bfloat162float(b[k - 1]);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    return acc;
}

}  // namespace compressor_detail

// The projections: grid (ceil(512 / 32) = 16, out_columns), block 1024 (32 warps), one warp per
// feature row d; kRatio = 1 or 2.
template <int kRatio>
__global__ __launch_bounds__(1024) void compressor_dot_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ wkv,
    const __nv_bfloat16* __restrict__ wgate, float* __restrict__ scratch, int k, int out_columns) {
    constexpr int kFeatures = 512;
    constexpr int kWarps = 32;
    const int g = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x) * kWarps + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (g >= out_columns || d >= kFeatures) return;
    const __nv_bfloat16* wrow = wkv + static_cast<std::int64_t>(d) * k;
    const __nv_bfloat16* grow = kRatio == 2 ? wgate + static_cast<std::int64_t>(d) * k : nullptr;
    float* slot = scratch + (static_cast<std::int64_t>(g) * kFeatures + d) * (2 * kRatio);
    for (int i = 0; i < kRatio; ++i) {
        const __nv_bfloat16* xt = x + static_cast<std::int64_t>(g * kRatio + i) * k;
        const float kv = compressor_detail::warp_dot(wrow, xt, k);
        const float sc = grow != nullptr ? compressor_detail::warp_dot(grow, xt, k) : 0.0f;
        if (lane == 0) {
            slot[i] = kv;
            slot[kRatio + i] = sc;
        }
    }
}

// The group combination and the output norm: one block per output column, 512 threads (thread d
// owns feature d); the mean square is reduced over the block as before.
template <int kRatio>
__global__ __launch_bounds__(512) void compressor_final_kernel(
    const float* __restrict__ scratch, const __nv_bfloat16* __restrict__ norm,
    __nv_bfloat16* __restrict__ out, int out_columns, float eps) {
    constexpr int kFeatures = 512;
    constexpr int kWarps = kFeatures / kWarpSize;
    __shared__ float warp_sums[kWarps];
    const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int d = static_cast<int>(threadIdx.x);
    const int g = static_cast<int>(blockIdx.x);
    if (g >= out_columns) return;
    const float* slot = scratch + (static_cast<std::int64_t>(g) * kFeatures + d) * (2 * kRatio);
    float z;
    if constexpr (kRatio == 1) {
        z = slot[0];
    } else {
        float kv[kRatio], sc[kRatio];
        for (int i = 0; i < kRatio; ++i) {
            kv[i] = slot[i];
            sc[i] = slot[kRatio + i];
        }
        float mx = sc[0];
        for (int i = 1; i < kRatio; ++i) mx = fmaxf(mx, sc[i]);
        float sum = 0.0f;
        for (int i = 0; i < kRatio; ++i) {
            sc[i] = expf(sc[i] - mx);
            sum += sc[i];
        }
        z = 0.0f;
        for (int i = 0; i < kRatio; ++i) z += (sc[i] / sum) * kv[i];
    }
    const float part = warp_reduce_sum(z * z);
    if (lane == 0) warp_sums[warp] = part;
    __syncthreads();
    if (warp == 0) {
        const float v = lane < kWarps ? warp_sums[lane] : 0.0f;
        const float total = warp_reduce_sum(v);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = rsqrtf(warp_sums[0] / static_cast<float>(kFeatures) + eps);
    out[static_cast<std::int64_t>(g) * kFeatures + d] = __float2bfloat16_rn(__bfloat162float(norm[d]) * z * inv);
}

}  // namespace infernix::ops
