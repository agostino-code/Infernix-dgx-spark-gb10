#pragma once

// infernix::ops - DeepSeek-V4.1 interleaved RoPE kernel (ds41_ref.py freqs_cis + rope_).
// Grid (T, rotary_dim / 2); the block's threads stride over the heads. Layout x [head_dim,
// heads, T]: d + head_dim * (h + heads * t); positions I32 [T].

#include "ops/common/math.cuh"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>

namespace infernix::ops {

__device__ __forceinline__ double rope_interleaved_freq(int p, int rotary_dim, float theta,
                                                        float factor, int original_max_positions,
                                                        float beta_fast, float beta_slow) {
    const double th = static_cast<double>(theta);
    double freq = pow(th, -2.0 * static_cast<double>(p) / static_cast<double>(rotary_dim));
    if (original_max_positions > 0) {
        const double orig = static_cast<double>(original_max_positions);
        const double pi = 3.14159265358979323846;
        const double d_fast = rotary_dim * log(orig / (2.0 * pi * static_cast<double>(beta_fast))) /
                              (2.0 * log(th));
        const double d_slow = rotary_dim * log(orig / (2.0 * pi * static_cast<double>(beta_slow))) /
                              (2.0 * log(th));
        double low = floor(d_fast);
        if (low < 0.0) low = 0.0;
        double high = ceil(d_slow);
        if (high > rotary_dim - 1) high = rotary_dim - 1;
        double denom = high - low;
        if (denom < 1e-3) denom = 1e-3;
        double ramp = (static_cast<double>(p) - low) / denom;
        ramp = ramp < 0.0 ? 0.0 : (ramp > 1.0 ? 1.0 : ramp);
        freq = freq / static_cast<double>(factor) * ramp + freq * (1.0 - ramp);
    }
    return freq;
}

__global__ void rope_interleaved_kernel(__nv_bfloat16* __restrict__ x,
                                        const std::int32_t* __restrict__ positions,
                                        std::int32_t head_dim, std::int32_t heads,
                                        std::int32_t rotary_dim, std::int32_t columns,
                                        float theta, float factor, std::int32_t original_max_positions,
                                        float beta_fast, float beta_slow, bool inverse) {
    const int t = static_cast<int>(blockIdx.x);
    const int p = static_cast<int>(blockIdx.y);  // pair index
    if (t >= columns) return;
    const double angle = static_cast<double>(positions[t]) *
                         rope_interleaved_freq(p, rotary_dim, theta, factor, original_max_positions,
                                               beta_fast, beta_slow);
    const float c = static_cast<float>(cos(angle));
    float s = static_cast<float>(sin(angle));
    if (inverse) s = -s;
    const int d0 = head_dim - rotary_dim + 2 * p;
    for (int h = static_cast<int>(threadIdx.x); h < heads; h += static_cast<int>(blockDim.x)) {
        const std::int64_t base = static_cast<std::int64_t>(d0) +
                                  static_cast<std::int64_t>(head_dim) * (h + heads * t);
        const float a = __bfloat162float(x[base]);
        const float b = __bfloat162float(x[base + 1]);
        x[base] = __float2bfloat16_rn(a * c - b * s);
        x[base + 1] = __float2bfloat16_rn(a * s + b * c);
    }
}

}  // namespace infernix::ops
