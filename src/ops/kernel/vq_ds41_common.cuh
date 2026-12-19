#pragma once

// infernix::ops - shared helpers for the DeepSeek-V4.1 DQVL v3 decode (tools/artifact/codecs/
// vq_ds41.py): the E4M3FN codeword decode and the little-endian header reads.

#include <cstdint>

namespace infernix::ops::vq_ds41_detail {

// E4M3FN byte -> f32 (sign bit 7, exp 6..3 bias 7, mant 2..0; exp 0 subnormal m*2^-9).
__device__ __forceinline__ float e4m3fn_decode(unsigned char code) {
    const int magnitude = code & 0x7F;
    if (magnitude == 0) return 0.0f;
    if (magnitude == 0x7F) return __int_as_float(0x7FC00000);  // NaN
    const int exponent = (code >> 3) & 0xF;
    const int mantissa = code & 7;
    float value;
    if (exponent == 0) {
        value = static_cast<float>(mantissa) * 0.001953125f;  // 2^-9
    } else {
        value = (1.0f + static_cast<float>(mantissa) / 8.0f) * ldexpf(1.0f, exponent - 7);
    }
    return (code & 0x80) ? -value : value;
}

__device__ __forceinline__ std::uint32_t read_u32(const unsigned char* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ std::uint64_t read_u64(const unsigned char* p) {
    return static_cast<std::uint64_t>(read_u32(p)) |
           (static_cast<std::uint64_t>(read_u32(p + 4)) << 32);
}

}  // namespace infernix::ops::vq_ds41_detail
