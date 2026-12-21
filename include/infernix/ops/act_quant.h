#pragma once

#include "core/tensor.h"

#include <cstdint>

namespace infernix::ops {

/**
 * DeepSeek-V4.1 MX8 activation quantization (ds41_ref.py `act_quant`; design §4): a round-trip FP8
 * e4m3 quantization with a UE8M0 (power-of-two) scale per 32 contiguous features of each row.
 *
 *   amax[g, t]    = max_{k in g} |x[k, t]|, clamped from below at 1e-4
 *   s[g, t]       = pow2_ceil(amax[g, t] / 448)       // smallest power of two >= amax / 448
 *   y[k, t]       = E4M3(clamp(x[k, t] / s, -448, 448), round to nearest even) * s
 *
 * x and out are BF16 [K, T] (K = 32 * groups, contiguous with K fastest), out rounded once to BF16
 * from y. block must be 32. This is an exact transform: the oracle is the same E4M3 grid and
 * power-of-two scale evaluated exactly.
 */
void act_quant(const Tensor& x, Tensor& out, std::int32_t block);

}  // namespace infernix::ops
