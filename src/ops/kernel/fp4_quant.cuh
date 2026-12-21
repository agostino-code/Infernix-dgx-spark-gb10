#pragma once

// infernix::ops - DeepSeek-V4.1 FP4 activation quantize/dequantize kernel (ds41_ref.py
// `fp4_quant`). One thread per (block, column): amax over the block, the scale (UE8M0 power of two
// or E4M3), the e2m1 round trip (ties to even) and the BF16 output. Layout: x/out [K, T]
// (k + K*t); the block is along the contiguous K features.

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace infernix::ops {

// 2^ceil(log2(v)) with an exact power of two returned unchanged (torch.frexp m == 0.5 rule).
__device__ __forceinline__ float fp4_pow2_ceil(float v) {
    int e;
    const float m = frexpf(v, &e);
    if (m == 0.5f) --e;
    return ldexpf(1.0f, e);
}

// Round to the e2m1 grid {0, .5, 1, 1.5, 2, 3, 4, 6}; the midpoints 0.25, 0.75, 1.25, 1.75, 2.5,
// 3.5, 5.0 round to the even-code neighbour (0, 1, 1, 2, 2, 4, 4), as the reference's bucketize +
// correction rule.
__device__ __forceinline__ float fp4_round(float y) {
    const float a = fabsf(y);
    float r;
    if (a <= 0.25f) r = 0.0f;
    else if (a < 0.75f) r = 0.5f;
    else if (a <= 1.25f) r = 1.0f;
    else if (a < 1.75f) r = 1.5f;
    else if (a <= 2.5f) r = 2.0f;
    else if (a < 3.5f) r = 3.0f;
    else if (a <= 5.0f) r = 4.0f;
    else r = 6.0f;
    return copysignf(r, y);
}

template <bool kE4m3>
__global__ void fp4_quant_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                 std::int32_t k, std::int32_t columns, std::int32_t block) {
    const std::int32_t g = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.y);
    if (t >= columns) return;
    const std::int64_t base =
        static_cast<std::int64_t>(g) * block + static_cast<std::int64_t>(k) * t;

    float amax = 0.0f;
    for (std::int32_t i = 0; i < block; ++i)
        amax = fmaxf(amax, fabsf(__bfloat162float(x[base + i])));
    float s;
    if constexpr (kE4m3) {
        const float v = fmaxf(amax, 6.0f * 0.001953125f) / 6.0f;  // 6 * 2^-9
        const __nv_fp8_storage_t code = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
        const __half_raw h = __nv_cvt_fp8_to_halfraw(code, __NV_E4M3);
        s = __half2float(__half(h));
    } else {
        const float v = fmaxf(amax, 6.0f * 1.1754943508222875e-38f) / 6.0f;  // 6 * 2^-126
        s = fp4_pow2_ceil(v);
    }
    for (std::int32_t i = 0; i < block; ++i) {
        float v = __fdiv_rn(__bfloat162float(x[base + i]), s);
        v = fminf(fmaxf(v, -6.0f), 6.0f);
        const float q = fp4_round(v);
        out[base + i] = __float2bfloat16_rn(__fmul_rn(q, s));
    }
}

}  // namespace infernix::ops
