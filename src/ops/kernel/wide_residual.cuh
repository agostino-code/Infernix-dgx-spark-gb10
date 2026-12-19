#pragma once

// infernix::ops - NemoChonk wide-residual read+norm and write kernels.

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

__device__ __forceinline__ float wide_sigmoid(float x) { return 1.0F / (1.0F + expf(-x)); }

// One block per token; blockDim.x threads cover H with a strided loop.
template <int kThreads>
__global__ void wide_residual_read_kernel(const __nv_bfloat16* __restrict__ streams,
                                          const __nv_bfloat16* __restrict__ read_logit,
                                          const __nv_bfloat16* __restrict__ weight,
                                          __nv_bfloat16* __restrict__ out, std::int32_t h,
                                          std::int32_t s_count, float eps) {
    __shared__ float factors[8];
    __shared__ float sums[32];
    const std::int32_t t = blockIdx.x;
    if (threadIdx.x < 8) {
        const float factor =
            threadIdx.x < s_count
                ? __bfloat162float(__float2bfloat16_rn(wide_sigmoid(__bfloat162float(read_logit[threadIdx.x]))))
                : 0.0F;
        factors[threadIdx.x] = factor;
    }
    __syncthreads();

    float local = 0.0F;
    for (std::int32_t i = threadIdx.x; i < h; i += kThreads) {
        float mix = 0.0F;
        for (std::int32_t s = 0; s < s_count; ++s) {
            const __nv_bfloat16 v = streams[(static_cast<std::int64_t>(s) * h + i) + static_cast<std::int64_t>(t) * s_count * h];
            mix = fmaf(factors[s], __bfloat162float(v), mix);
        }
        const float x = __bfloat162float(__float2bfloat16_rn(mix));
        local = fmaf(x, x, local);
    }
    // Warp reduction, then one atomic per warp into the block sum.
    for (int offset = 16; offset > 0; offset >>= 1) {
        local += __shfl_down_sync(0xFFFFFFFFU, local, offset);
    }
    const std::int32_t lane = threadIdx.x & 31;
    const std::int32_t warp = threadIdx.x >> 5;
    if (lane == 0) sums[warp] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0F;
        const std::int32_t warps = (kThreads + 31) / 32;
        for (std::int32_t w = 0; w < warps; ++w) total += sums[w];
        sums[0] = rsqrtf(total / static_cast<float>(h) + eps);
    }
    __syncthreads();
    const float inv_rms = sums[0];
    for (std::int32_t i = threadIdx.x; i < h; i += kThreads) {
        float mix = 0.0F;
        for (std::int32_t s = 0; s < s_count; ++s) {
            const __nv_bfloat16 v = streams[(static_cast<std::int64_t>(s) * h + i) + static_cast<std::int64_t>(t) * s_count * h];
            mix = fmaf(factors[s], __bfloat162float(v), mix);
        }
        const float x = __bfloat162float(__float2bfloat16_rn(mix));
        out[static_cast<std::int64_t>(i) + static_cast<std::int64_t>(t) * h] =
            __float2bfloat16_rn(x * inv_rms * __bfloat162float(weight[i]));
    }
}

template <int kThreads>
__global__ void wide_residual_write_kernel(const __nv_bfloat16* __restrict__ streams,
                                           const __nv_bfloat16* __restrict__ update,
                                           const __nv_bfloat16* __restrict__ write_logit,
                                           const __nv_bfloat16* __restrict__ retention_logit,
                                           __nv_bfloat16* __restrict__ out, std::int32_t h,
                                           std::int32_t s_count, float max_forget,
                                           std::int64_t n) {
    __shared__ float write_factors[8];
    __shared__ float retention_factors[8];
    if (threadIdx.x < 8) {
        if (threadIdx.x < s_count) {
            // The reference casts both factors to the streams' dtype before the update
            // (write.to(residuals.dtype), retention.to(residuals.dtype)).
            write_factors[threadIdx.x] = __bfloat162float(__float2bfloat16_rn(
                2.0F * wide_sigmoid(__bfloat162float(write_logit[threadIdx.x]))));
            retention_factors[threadIdx.x] = __bfloat162float(__float2bfloat16_rn(
                1.0F - max_forget * wide_sigmoid(-__bfloat162float(retention_logit[threadIdx.x]))));
        } else {
            write_factors[threadIdx.x] = 0.0F;
            retention_factors[threadIdx.x] = 1.0F;
        }
    }
    __syncthreads();
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (idx >= n) return;
    const std::int64_t rows = static_cast<std::int64_t>(s_count) * h;
    const std::int32_t t = static_cast<std::int32_t>(idx / rows);
    const std::int32_t row = static_cast<std::int32_t>(idx % rows);
    const std::int32_t s = row / h;
    const std::int32_t i = row % h;
    const float x = __bfloat162float(streams[idx]);
    const float u = __bfloat162float(update[static_cast<std::int64_t>(i) + static_cast<std::int64_t>(t) * h]);
    // residuals * retention is materialized as BF16 before addcmul(update, write) in the
    // reference; the product and the sum are then FP32, rounded once to BF16.
    const float retained = __bfloat162float(__float2bfloat16_rn(x * retention_factors[s]));
    const float v = __fmaf_rn(u, write_factors[s], retained);
    out[idx] = __float2bfloat16_rn(v);
}

} // namespace infernix::ops
