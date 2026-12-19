#pragma once

// InferNix ops - OCP MXFP4 (E2M1, g32 E8M0) stored-matrix decode kernel.
// E2M1 code c: magnitude LUT[c & 7], negated when bit 3 is set; scales are UE8M0 words.

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

__device__ __forceinline__ float e2m1_magnitude(unsigned code) {
    constexpr float kLut[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    return kLut[code & 7U];
}

__global__ void mxfp4_dequant_kernel(const std::uint8_t* __restrict__ codes,
                                     const std::uint8_t* __restrict__ scales,
                                     __nv_bfloat16* __restrict__ out, std::int32_t n,
                                     std::int32_t k) {
    // One thread per (row, group of 32 K elements).
    const std::int32_t groups = k / 32;
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = static_cast<std::int64_t>(n) * groups;
    if (idx >= total) return;
    const std::int32_t row = static_cast<std::int32_t>(idx / groups);
    const std::int32_t group = static_cast<std::int32_t>(idx % groups);
    const std::uint8_t* bytes = codes + static_cast<std::int64_t>(row) * (k / 2) + group * 16;
    const std::uint8_t e =
        scales[((row >> 4) * groups + group) * 16 + (row & 15)];
    const float scale = ldexpf(1.0F, static_cast<int>(e) - 127);
    __nv_bfloat16* dst = out + static_cast<std::int64_t>(row) * k + group * 32;
    for (std::int32_t i = 0; i < 16; ++i) {
        const std::uint8_t byte = bytes[i];
        const unsigned low = byte & 0x0FU;
        const unsigned high = byte >> 4;
        const float lo = e2m1_magnitude(low) * scale;
        const float hi = e2m1_magnitude(high) * scale;
        dst[2 * i] = __float2bfloat16_rn(low & 8U ? -lo : lo);
        dst[2 * i + 1] = __float2bfloat16_rn(high & 8U ? -hi : hi);
    }
}

} // namespace infernix::ops
