#pragma once

#include "core/tensor.h"

#include <cstdint>

namespace infernix::ops {

/**
 * DeepSeek-V4.1 Engram gate and update (design §4; ds41_ref.py `Engram.__call__`). With the
 * wkv projection split into key (stream s, feature d) and value (feature d) and w = q_weight *
 * k_weight:
 *
 *   rstd[s]   = rsqrt(mean_d h[s,d]^2 + eps) * rsqrt(mean_d key[s,d]^2 + eps)
 *   dot[s]    = (sum_d h[s,d] * w[s,d] * key[s,d]) * rstd[s] * D^-0.5
 *   gate[s]   = sigmoid(copysign(sqrt(max(|dot[s]|, 1e-6)), dot[s]))
 *   out[s,d]  = bf16( h[s,d] + gate[s] * value[d] )
 *
 * h is BF16 [hc * D, T] (the residual, stream s at s*D + d + hc*D*t); kv is BF16
 * [(hc+1) * D, T] (the engram wkv output: key at s*D + d, value at hc*D + d, token stride
 * (hc+1)*D); q_weight and k_weight are FP32 [D, hc] (index d + D*s); out is BF16 [hc*D, T].
 * The arithmetic is FP32 from the represented BF16 inputs and the FP32 weights with one round to
 * BF16 per output; the oracle is the formula in FP64. hc > 0; D > 0; eps > 0; T > 0.
 */
void engram_gate(const Tensor& h, const Tensor& kv, const Tensor& q_weight, const Tensor& k_weight,
                 Tensor& out, std::int32_t hc, std::int32_t dim, float eps);

}  // namespace infernix::ops
