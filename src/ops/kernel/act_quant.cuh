#pragma once

// infernix::ops - DeepSeek-V4.1 MX8 activation quantization kernel (ds41_ref.py `act_quant`):
// one thread per 32-feature block of one token column. Layout: BF16 [K, T], k + K*t.

#include "ops/kernel/act_quant_common.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

// One thread per (group, column): amax over the 32 features, the power-of-two scale, then the
// E4M3 round trip (satfinite, round to nearest even) and the BF16 output rounding.
__global__ void act_quant_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                 std::int32_t k, std::int32_t columns, std::int32_t block) {
    const std::int32_t g = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.y);
    if (t >= columns) return;
    const std::int64_t base = static_cast<std::int64_t>(g) * block + static_cast<std::int64_t>(k) * t;

    float amax = 0.0f;
    for (std::int32_t i = 0; i < block; ++i)
        amax = fmaxf(amax, fabsf(__bfloat162float(x[base + i])));
    amax = fmaxf(amax, 1e-4f);
    const float s = act_quant_pow2_ceil(amax / 448.0f);
    for (std::int32_t i = 0; i < block; ++i) {
        const float v = __fdiv_rn(__bfloat162float(x[base + i]), s);
        const float q = act_quant_e4m3_value(v);
        out[base + i] = __float2bfloat16_rn(__fmul_rn(q, s));
    }
}

}  // namespace infernix::ops
