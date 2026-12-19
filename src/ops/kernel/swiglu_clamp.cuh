#pragma once

// infernix::ops - DeepSeek-V4.1 clamped SwiGLU kernel (ds41_ref.py Layer.moe, swiglu_limit 10):
// g' = min(g, limit), u' = clamp(u, -limit, limit), out = bf16(silu(g') * u').

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

__global__ void swiglu_clamp_kernel(const __nv_bfloat16* __restrict__ gate,
                                    const __nv_bfloat16* __restrict__ up,
                                    __nv_bfloat16* __restrict__ out, std::int64_t n, float limit) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = fminf(__bfloat162float(gate[i]), limit);
    const float u = fminf(fmaxf(__bfloat162float(up[i]), -limit), limit);
    out[i] = __float2bfloat16_rn((g / (1.0f + expf(-g))) * u);
}

}  // namespace infernix::ops
