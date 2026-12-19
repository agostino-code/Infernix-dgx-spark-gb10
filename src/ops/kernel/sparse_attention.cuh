#pragma once

// infernix::ops - DeepSeek-V4.1 sparse MLA attention kernel (ds41_ref.py sparse_attn).
// One block per (query t, head h): 512 threads = 16 warps, each warp owns a stripe of the
// selected rows (j = warp, warp + 16, ...) and computes the row's dot product with the head's
// 512-dim query over the warp's 32 lanes (16 dims each, bf16x2 loads), a warp shuffle tree
// (no barrier per row). The scores' max and softmax sums reduce over the block; the weighted
// gather then runs per warp over the same stripe and the 16 warps' 512-dim partials merge in
// shared memory. Layout: q/out [D=512, H=64, T] (d + 512*(h + 64*t)); kv [512, n] (d + 512*idx);
// idxs [k, T] (j + k*t); sink [H]. Shared: scores[k] + q[512] + part[16 * 512] floats
// (37.4 KB at k = 640; the wrapper admits k <= 3584).

#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

namespace sparse_attention_detail {

__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

// One warp's stripe dot: the query pairs come from the shared floats, the row's bf16 pairs from
// the global (coalesced 128-byte warp loads).
__device__ __forceinline__ float stripe_dot(const float* qsh, const __nv_bfloat16* row, int lane) {
    constexpr int kPairs = 256;  // 512 / 2
    float dot = 0.0f;
    for (int p = lane; p < kPairs; p += 32) {
        const float2 q2 = *reinterpret_cast<const float2*>(qsh + 2 * p);
        const float2 kv2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + 2 * p));
        dot += q2.x * kv2.x + q2.y * kv2.y;
    }
    return dot;
}

// One warp's stripe weighted gather into 16 float pairs (the lane's dims: 2 * (lane + 32 * i)).
__device__ __forceinline__ void stripe_gather(const __nv_bfloat16* row, float p, int lane, float* acc) {
    constexpr int kPairs = 256;
    int i = 0;
    for (int pp = lane; pp < kPairs; pp += 32, ++i) {
        const float2 kv2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + 2 * pp));
        acc[2 * i] += p * kv2.x;
        acc[2 * i + 1] += p * kv2.y;
    }
}

}  // namespace sparse_attention_detail

// kHeadDim = 512, kHeads = 64.
template <int kHeadDim, int kHeads>
__global__ __launch_bounds__(kHeadDim) void sparse_attention_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kv,
    const float* __restrict__ sink, const std::int32_t* __restrict__ idxs,
    __nv_bfloat16* __restrict__ out, std::int32_t n, std::int32_t columns, std::int32_t k,
    float scale) {
    constexpr int kWarps = kHeadDim / kWarpSize;
    __shared__ float warp_totals[kWarps];
    extern __shared__ float sh[];  // scores[k] | qsh[512] | part[16 * 512]
    float* scores = sh;
    // The q buffer starts on an even float index: its float2 pair reads need 8-byte alignment
    // (k may be odd).
    float* qsh = sh + ((k + 1) & ~1);
    float* part = qsh + kHeadDim;

    const int d = static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    if (t >= columns) return;
    const __nv_bfloat16* qh = q + static_cast<std::int64_t>(t) * kHeads * kHeadDim + h * kHeadDim;
    const std::int32_t* idx_row = idxs + static_cast<std::int64_t>(t) * k;
    qsh[d] = __bfloat162float(qh[d]);  // qh is the head's base; the thread d loads dim d
    __syncthreads();

    const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp = static_cast<int>(threadIdx.x) >> 5;

    // The scores: the warp's stripe of the k rows, a warp shuffle tree per row.
    for (int j = warp; j < k; j += kWarps) {
        const int idx = idx_row[j];
        float dot = 0.0f;
        if (idx >= 0) {
            dot = sparse_attention_detail::stripe_dot(qsh, kv + static_cast<std::int64_t>(idx) * kHeadDim, lane);
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        if (lane == 0) scores[j] = idx < 0 ? -INFINITY : dot * scale;
    }
    __syncthreads();

    // The softmax: the max and the sum over the block (each thread folds its j's of the stripe).
    float mx = -INFINITY;
    for (int j = d; j < k; j += kHeadDim) mx = fmaxf(mx, scores[j]);
    mx = sparse_attention_detail::warp_max(mx);
    if (lane == 0) warp_totals[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float x = lane < kWarps ? warp_totals[lane] : -INFINITY;
        x = sparse_attention_detail::warp_max(x);
        if (lane == 0) warp_totals[0] = fmaxf(x, -1e30f);
    }
    __syncthreads();
    const float m = warp_totals[0];
    __syncthreads();  // before the l reduction rewrites the totals slot
    float l = 0.0f;
    for (int j = d; j < k; j += kHeadDim) {
        const float p = expf(scores[j] - m);
        scores[j] = p;
        l += p;
    }
    l = warp_reduce_sum(l);
    if (lane == 0) warp_totals[warp] = l;
    __syncthreads();
    if (warp == 0) {
        const float x = lane < kWarps ? warp_totals[lane] : 0.0f;
        const float total = warp_reduce_sum(x);
        if (lane == 0) warp_totals[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / (warp_totals[0] + expf(sink[h] - m));

    // The weighted gather: the warp's stripe, 16 dim pairs per lane; the warps' partials merge.
    float acc[16];
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    for (int j = warp; j < k; j += kWarps) {
        const int idx = idx_row[j];
        if (idx < 0) continue;
        sparse_attention_detail::stripe_gather(
            kv + static_cast<std::int64_t>(idx) * kHeadDim, scores[j] * inv, lane, acc);
    }
    for (int i = 0; i < 8; ++i) {  // the lane's 8 pairs: dims 2 * (lane + 32 * i), +1
        const int dd = 2 * (lane + 32 * i);
        part[warp * kHeadDim + dd] = acc[2 * i];
        part[warp * kHeadDim + dd + 1] = acc[2 * i + 1];
    }
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < kWarps; ++w) total += part[w * kHeadDim + d];
    out[static_cast<std::int64_t>(t) * kHeads * kHeadDim + h * kHeadDim + d] = __float2bfloat16_rn(total);
}

}  // namespace infernix::ops
