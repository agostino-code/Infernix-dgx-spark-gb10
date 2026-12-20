#pragma once

// infernix::ops - NemoChonk sigmoid router kernels.

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

// One warp per expert: the lanes read the expert's gate row (row-major [experts, k]) and the
// token column in coalesced 64-byte chunks, accumulate the dot product in FP32 and reduce across
// the warp; lane 0 stores sigmoid(logit) to scores[e, t] (FP32).
template <int kWarps>
__global__ void sigmoid_router_scores_kernel(const __nv_bfloat16* __restrict__ x,
                                             const __nv_bfloat16* __restrict__ gate,
                                             float* __restrict__ scores, std::int32_t k,
                                             std::int32_t experts, std::int32_t tokens) {
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t warp = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t e    = static_cast<std::int32_t>(blockIdx.x) * kWarps + warp;
    if (t >= tokens || e >= experts) return;
    const __nv_bfloat16* row = gate + static_cast<std::int64_t>(e) * k;
    const __nv_bfloat16* col = x + static_cast<std::int64_t>(t) * k;
    float acc = 0.0F;
    for (std::int32_t i = lane; i < k; i += 32) {
        acc = fmaf(__bfloat162float(row[i]), __bfloat162float(col[i]), acc);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    if (lane == 0) {
        scores[e + static_cast<std::int64_t>(t) * experts] = 1.0F / (1.0F + expf(-acc));
    }
}

// Vectorized gate-reusing router scores kernel: each warp reads one expert's gate row via uint4
// and scores up to 4 tokens in a single pass.
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
    sigmoid_router_scores_vec_kernel(const __nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ gate,
                                     float* __restrict__ scores, std::int32_t k,
                                     std::int32_t experts, std::int32_t tokens) {
    const std::int32_t t0   = static_cast<std::int32_t>(blockIdx.y) * 4;
    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t warp = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t e    = static_cast<std::int32_t>(blockIdx.x) * kWarps + warp;
    if (t0 >= tokens || e >= experts) return;
    const std::int32_t k_u4 = k >> 3;
    const uint4* row = reinterpret_cast<const uint4*>(gate + static_cast<std::int64_t>(e) * k);
    const bool v1 = (t0 + 1) < tokens;
    const bool v2 = (t0 + 2) < tokens;
    const bool v3 = (t0 + 3) < tokens;
    const uint4* c0 = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t0) * k);
    const uint4* c1 = v1 ? reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t0 + 1) * k) : c0;
    const uint4* c2 = v2 ? reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t0 + 2) * k) : c0;
    const uint4* c3 = v3 ? reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t0 + 3) * k) : c0;
    float a0 = 0.0F, a1 = 0.0F, a2 = 0.0F, a3 = 0.0F;
    for (std::int32_t i = lane; i < k_u4; i += 32) {
        const uint4 gv = row[i];
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const uint4 xv0 = c0[i];
        const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const uint4 xv1 = v1 ? c1[i] : xv0;
        const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const uint4 xv2 = v2 ? c2[i] : xv0;
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
        const uint4 xv3 = v3 ? c3[i] : xv0;
        const __nv_bfloat162* x3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 fg = __bfloat1622float2(g2[j]);
            const float2 f0 = __bfloat1622float2(x0[j]);
            a0 = fmaf(fg.x, f0.x, fmaf(fg.y, f0.y, a0));
            if (v1) {
                const float2 f1 = __bfloat1622float2(x1[j]);
                a1 = fmaf(fg.x, f1.x, fmaf(fg.y, f1.y, a1));
            }
            if (v2) {
                const float2 f2 = __bfloat1622float2(x2[j]);
                a2 = fmaf(fg.x, f2.x, fmaf(fg.y, f2.y, a2));
            }
            if (v3) {
                const float2 f3 = __bfloat1622float2(x3[j]);
                a3 = fmaf(fg.x, f3.x, fmaf(fg.y, f3.y, a3));
            }
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFU, a0, offset);
        if (v1) a1 += __shfl_down_sync(0xFFFFFFFFU, a1, offset);
        if (v2) a2 += __shfl_down_sync(0xFFFFFFFFU, a2, offset);
        if (v3) a3 += __shfl_down_sync(0xFFFFFFFFU, a3, offset);
    }
    if (lane == 0) {
        scores[e + static_cast<std::int64_t>(t0) * experts] = 1.0F / (1.0F + expf(-a0));
        if (v1) scores[e + static_cast<std::int64_t>(t0 + 1) * experts] = 1.0F / (1.0F + expf(-a1));
        if (v2) scores[e + static_cast<std::int64_t>(t0 + 2) * experts] = 1.0F / (1.0F + expf(-a2));
        if (v3) scores[e + static_cast<std::int64_t>(t0 + 3) * experts] = 1.0F / (1.0F + expf(-a3));
    }
}

// One block (256 threads) per token: parallel argmax reduction preserving exact tie-breaking
// (higher selector wins; ties pick the lower expert id).
__global__ void __launch_bounds__(256)
    sigmoid_router_select_kernel(const float* __restrict__ scores,
                                 const float* __restrict__ bias,
                                 std::int32_t* __restrict__ idx,
                                 float* __restrict__ wt, std::int32_t experts,
                                 std::int32_t topk, float route_scale) {
    extern __shared__ float selector[];
    __shared__ float w_val[8];
    __shared__ std::int32_t w_idx[8];
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t lane = tid & 31;
    const std::int32_t warp = tid >> 5;
    for (std::int32_t e = tid; e < experts; e += 256) {
        selector[e] = scores[e + static_cast<std::int64_t>(t) * experts] + bias[e];
    }
    __syncthreads();
    std::int32_t* dst_idx = idx + static_cast<std::int64_t>(t) * topk;
    float* dst_wt         = wt + static_cast<std::int64_t>(t) * topk;
    float sum             = 0.0F;
    for (std::int32_t j = 0; j < topk; ++j) {
        float best_val        = -3.402823e38F;
        std::int32_t best_id  = -1;
        for (std::int32_t e = tid; e < experts; e += 256) {
            const float v = selector[e];
            if (v > best_val || (v == best_val && (best_id < 0 || e < best_id))) {
                best_val = v;
                best_id  = e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov       = __shfl_down_sync(0xFFFFFFFFU, best_val, off);
            const std::int32_t oi = __shfl_down_sync(0xFFFFFFFFU, best_id, off);
            if (ov > best_val || (ov == best_val && oi >= 0 && (best_id < 0 || oi < best_id))) {
                best_val = ov;
                best_id  = oi;
            }
        }
        if (lane == 0) {
            w_val[warp] = best_val;
            w_idx[warp] = best_id;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = -3.402823e38F;
            std::int32_t bi = -1;
            for (int w = 0; w < 8; ++w) {
                const float ov = w_val[w];
                const std::int32_t oi = w_idx[w];
                if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (bi >= 0) {
                std::int32_t* slot = reinterpret_cast<std::int32_t*>(&selector[bi]);
                slot[0]            = -0x7F000000;
            }
            const float sc = bi >= 0 ? scores[bi + static_cast<std::int64_t>(t) * experts] : 0.0F;
            dst_idx[j]     = bi;
            dst_wt[j]      = sc;
            sum += sc;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float inv = sum > 0.0F ? route_scale / sum : 0.0F;
        for (std::int32_t j = 0; j < topk; ++j) dst_wt[j] *= inv;
    }
}

} // namespace infernix::ops
