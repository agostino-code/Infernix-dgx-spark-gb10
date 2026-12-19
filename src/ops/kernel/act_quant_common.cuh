#pragma once

// infernix::ops - shared helpers of the DeepSeek-V4.1 MX8 activation quantisation (ds41_ref.py
// act_quant): the power-of-two scale and the E4M3 round trip, used by the act_quant Op and the
// routed-expert Op's in-kernel activation quantisation.

#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace infernix::ops {

// 2^ceil(log2(v)) for v > 0, with an exact power of two returned unchanged (torch.frexp's m ==
// 0.5 rule of the reference pow2_ceil / the kernels' fast_round_scale).
__device__ __forceinline__ float act_quant_pow2_ceil(float v) {
    int e;
    const float m = frexpf(v, &e);
    if (m == 0.5f) --e;
    return ldexpf(1.0f, e);
}

// One value: clamp to +-448, round to E4M3FN (satfinite, RNE) and come back as f32.
__device__ __forceinline__ float act_quant_e4m3_value(float v) {
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    const __nv_fp8_storage_t code = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    const __half_raw h = __nv_cvt_fp8_to_halfraw(code, __NV_E4M3);
    return __half2float(__half(h));
}

}  // namespace infernix::ops
