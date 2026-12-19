#pragma once

// infernix::ops - mHC (multi-head hyper-connection) mixing kernels for DeepSeek-V4.1
// (DeepInfer v4_modules/mhc_ops.py + mhc_modeling.py, TileKernels mhc/). Layouts are the engine
// convention: contiguous arrays with ne[0] fastest (rows of `width` per token column), i.e. the
// residual R[s*H + d, t] is at t*width + s*hidden + d.

#include "ops/common/math.cuh"
#include "core/pdl.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

__device__ __forceinline__ float mhc_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// The 24 mixing coefficients of one sublayer: one block per column t (256 threads cooperate on
// the width-20480 reductions: the squared-norm and the 24 dot products, whose partial sums are
// warp-reduced and then combined from the 8 warp partials). The per-coefficient arithmetic is
// the same FP32 accumulate; only the summation order differs (the Op's criterion is the BF16/
// FP32 bound against the FP64 oracle). Thread 0 then runs the small split/softmax/Sinkhorn pass:
// pre (sigmoid + pre_eps), post (sigmoid * post_mult), comb (softmax over k + eps, column
// normalise over j + eps, then sinkhorn_iters - 1 row-then-column passes).
// The per-column finalise: mixes (scaled by the inverse RMS), pre/post (sigmoid), comb
// (softmax, column normalise, Sinkhorn passes) and the outputs. Called by thread 0 of the column's
// block after the dot reductions (mixes_sh[i] and sq from the coefficients' sums).
template <std::int32_t kS, std::int32_t kC>
__device__ __forceinline__ void mhc_mixes_finalize(const float* __restrict__ mixes_sh, float sq,
                                                   const float* __restrict__ scale,
                                                   const float* __restrict__ base,
                                                   float* __restrict__ pre, float* __restrict__ post,
                                                   float* __restrict__ comb, std::int32_t width,
                                                   std::int32_t columns, std::int32_t t, float norm_eps,
                                                   float pre_eps, float post_mult,
                                                   std::uint32_t sinkhorn_iters, float sinkhorn_eps) {
    constexpr std::int32_t kCoefficients = kC;
    const float inv_rms = rsqrtf(sq / static_cast<float>(width) + norm_eps);
    float mixes[kCoefficients];
    for (std::int32_t i = 0; i < kCoefficients; ++i) mixes[i] = mixes_sh[i] * inv_rms;
    float pre_v[kS], post_v[kS], comb_v[kS * kS];
    const float s0 = scale[0], s1 = scale[1], s2 = scale[2];
    for (std::int32_t s = 0; s < kS; ++s) {
        pre_v[s] = mhc_sigmoid(mixes[s] * s0 + base[s]) + pre_eps;
        post_v[s] = mhc_sigmoid(mixes[kS + s] * s1 + base[kS + s]) * post_mult;
    }
    for (std::int32_t j = 0; j < kS; ++j)
        for (std::int32_t k = 0; k < kS; ++k)
            comb_v[j * kS + k] = mixes[2 * kS + j * kS + k] * s2 + base[2 * kS + j * kS + k];

    // Softmax over k, then + sinkhorn_eps.
    for (std::int32_t j = 0; j < kS; ++j) {
        float m = -INFINITY;
        for (std::int32_t k = 0; k < kS; ++k) m = fmaxf(m, comb_v[j * kS + k]);
        float sum = 0.0f;
        for (std::int32_t k = 0; k < kS; ++k) {
            comb_v[j * kS + k] = expf(comb_v[j * kS + k] - m);
            sum += comb_v[j * kS + k];
        }
        for (std::int32_t k = 0; k < kS; ++k) comb_v[j * kS + k] = comb_v[j * kS + k] / sum + sinkhorn_eps;
    }
    // Column normalise over j (+ eps), then the repeated row/column passes.
    {
        float cs[kS];
        for (std::int32_t k = 0; k < kS; ++k) {
            float s = sinkhorn_eps;
            for (std::int32_t j = 0; j < kS; ++j) s += comb_v[j * kS + k];
            cs[k] = s;
        }
        for (std::int32_t j = 0; j < kS; ++j)
            for (std::int32_t k = 0; k < kS; ++k) comb_v[j * kS + k] /= cs[k];
    }
    for (std::uint32_t it = 1; it < sinkhorn_iters; ++it) {
        float rs[kS];
        for (std::int32_t j = 0; j < kS; ++j) {
            float s = sinkhorn_eps;
            for (std::int32_t k = 0; k < kS; ++k) s += comb_v[j * kS + k];
            rs[j] = s;
        }
        for (std::int32_t j = 0; j < kS; ++j)
            for (std::int32_t k = 0; k < kS; ++k) comb_v[j * kS + k] /= rs[j];
        float cs[kS];
        for (std::int32_t k = 0; k < kS; ++k) {
            float s = sinkhorn_eps;
            for (std::int32_t j = 0; j < kS; ++j) s += comb_v[j * kS + k];
            cs[k] = s;
        }
        for (std::int32_t j = 0; j < kS; ++j)
            for (std::int32_t k = 0; k < kS; ++k) comb_v[j * kS + k] /= cs[k];
    }

    for (std::int32_t s = 0; s < kS; ++s) {
        pre[s + kS * t] = pre_v[s];
        post[s + kS * t] = post_v[s];
    }
    for (std::int32_t j = 0; j < kS; ++j)
        for (std::int32_t k = 0; k < kS; ++k)
            comb[j * kS + k + (kS * kS) * t] = comb_v[j * kS + k];
}

// The partial dots over a width slice: grid (columns, split), 256 threads; writes the coefficients'
// partial sums [split, columns, kCoefficients + 1] (the last entry: the squared norm).
template <std::int32_t kS, std::int32_t kC>
__launch_bounds__(256) __global__ void mhc_mixes_partial_kernel(
    const __nv_bfloat16* __restrict__ residual, const float* __restrict__ fn,
    float* __restrict__ partial, std::int32_t hidden, std::int32_t columns, std::int32_t split) {
    constexpr std::int32_t kCoefficients = kC;
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t slice = static_cast<std::int32_t>(blockIdx.y);
    if (t >= columns) return;
    const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t nth = static_cast<std::int32_t>(blockDim.x);
    const std::int32_t width = kS * hidden;
    const __nv_bfloat16* x = residual + static_cast<std::int64_t>(t) * width;
    const std::int32_t per = (width + split - 1) / split;
    const std::int32_t w0 = slice * per;
    const std::int32_t w1 = w0 + per < width ? w0 + per : width;
    float sq = 0.0f;
    float acc[kCoefficients];
    for (std::int32_t i = 0; i < kCoefficients; ++i) acc[i] = 0.0f;
    for (std::int32_t w = w0 + tid; w < w1; w += nth) {
        const float xv = __bfloat162float(x[w]);
        sq += xv * xv;
        for (std::int32_t i = 0; i < kCoefficients; ++i)
            acc[i] += fn[static_cast<std::int64_t>(i) * width + w] * xv;
    }
    __shared__ float warp_acc[8][kCoefficients + 1];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (std::int32_t i = 0; i <= kCoefficients; ++i) {
        float v = (i == kCoefficients) ? sq : acc[i];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) warp_acc[warp][i] = v;
    }
    __syncthreads();
    const int nwarps = (nth + 31) / 32;
    if (tid <= kCoefficients) {
        float total = 0.0f;
        for (int wI = 0; wI < nwarps; ++wI) total += warp_acc[wI][tid];
        partial[(static_cast<std::int64_t>(slice) * columns + t) * (kCoefficients + 1) + tid] = total;
    }
}

// The finalise after the slices: grid (columns), 256 threads; thread i <= kCoefficients reduces the
// partial sums over the slices, then thread 0 runs the mixes' finalise.
template <std::int32_t kS, std::int32_t kC>
__launch_bounds__(256) __global__ void mhc_mixes_final_kernel(
    const float* __restrict__ partial, const float* __restrict__ scale, const float* __restrict__ base,
    float* __restrict__ pre, float* __restrict__ post, float* __restrict__ comb,
    std::int32_t hidden, std::int32_t columns, std::int32_t split, float norm_eps, float pre_eps,
    float post_mult, std::uint32_t sinkhorn_iters, float sinkhorn_eps) {
    constexpr std::int32_t kCoefficients = kC;
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.x);
    if (t >= columns) return;
    const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
    __shared__ float mixes_sh[kCoefficients];
    __shared__ float sq_sh;
    if (tid <= kCoefficients) {
        float total = 0.0f;
        for (std::int32_t s = 0; s < split; ++s)
            total += partial[(static_cast<std::int64_t>(s) * columns + t) * (kCoefficients + 1) + tid];
        if (tid < kCoefficients) {
            mixes_sh[tid] = total;
        } else {
            sq_sh = total;
        }
    }
    __syncthreads();
    if (tid == 0) {
        mhc_mixes_finalize<kS, kC>(mixes_sh, sq_sh, scale, base, pre, post, comb, kS * hidden, columns, t,
                                    norm_eps, pre_eps, post_mult, sinkhorn_iters, sinkhorn_eps);
    }
}

// hc_pre: out[d, t] = sum_s pre[s, t] * R[s*H + d, t], FP32 accumulate, one BF16 rounding.
__global__ void mhc_pre_apply_kernel(
    const __nv_bfloat16* __restrict__ residual,  // [S*H, T]: t*width + s*hidden + d
    const float* __restrict__ pre,               // [S, T]: s + S*t
    __nv_bfloat16* __restrict__ out,             // [H, T]: d + hidden*t
    std::int32_t hidden, std::int32_t columns, std::int32_t streams) {
    const std::int32_t d = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.y);
    if (d >= hidden || t >= columns) return;
    const std::int32_t width = streams * hidden;
    const __nv_bfloat16* x = residual + static_cast<std::int64_t>(t) * width;
    float acc = 0.0f;
    for (std::int32_t s = 0; s < streams; ++s)
        acc += pre[s + streams * t] * __bfloat162float(x[s * hidden + d]);
    out[static_cast<std::int64_t>(t) * hidden + d] = __float2bfloat16_rn(acc);
}

// hc_post: out[k*H + d, t] = post[k, t] * f[d, t] + sum_j P[j, k, t] * R[j*H + d, t], FP32
// accumulate, one BF16 rounding.
__global__ void mhc_post_kernel(
    const __nv_bfloat16* __restrict__ f,         // [H, T]: d + hidden*t
    const __nv_bfloat16* __restrict__ residual,  // [S*H, T]: t*width + j*hidden + d
    const float* __restrict__ post,              // [S, T]: k + S*t
    const float* __restrict__ comb,              // [S*S, T]: (j*S + k) + S*S*t
    __nv_bfloat16* __restrict__ out,             // [S*H, T]
    std::int32_t hidden, std::int32_t columns, std::int32_t streams) {
    const std::int32_t d = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.y);
    if (d >= hidden || t >= columns) return;
    const std::int32_t width = streams * hidden;
    const __nv_bfloat16* x = residual + static_cast<std::int64_t>(t) * width;
    __nv_bfloat16* y = out + static_cast<std::int64_t>(t) * width;
    const float fv = __bfloat162float(f[static_cast<std::int64_t>(t) * hidden + d]);
    for (std::int32_t k = 0; k < streams; ++k) {
        float acc = post[k + streams * t] * fv;
        for (std::int32_t j = 0; j < streams; ++j)
            acc += comb[(j * streams + k) + streams * streams * t] *
                   __bfloat162float(x[j * hidden + d]);
        y[k * hidden + d] = __float2bfloat16_rn(acc);
    }
}

}  // namespace infernix::ops


