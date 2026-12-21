#pragma once

#include "core/tensor.h"

#include <cstdint>

namespace infernix::ops {

/**
 * DeepSeek-V4.1 interleaved RoPE (design §4; ds41_ref.py `freqs_cis` + `rope_`): the last
 * rotary_dim dimensions of each head are rotated as (even, odd) pairs by e^{i angle}, with an
 * optional YaRN frequency ramp. The existing `rope` Op is the split-half (NeoX) rotation.
 *
 *   freq[p]   = theta^(-2p / rotary_dim)                            // p in [0, rotary_dim/2)
 *   YaRN:     d(beta) = R ln(orig / (2 pi beta)) / (2 ln theta)
 *             low = max(floor(d(beta_fast)), 0);  high = min(ceil(d(beta_slow)), R - 1)
 *             ramp = clamp((p - low) / max(high - low, 1e-3), 0, 1)
 *             freq[p] = freq[p] / factor * ramp + freq[p] * (1 - ramp)
 *   angle(p,t) = position[t] * freq[p]
 *   x[d0 + 2p, h, t]'   = x0 cos - x1 sin     // x0 = x[d0+2p, h, t], x1 = x[d0+2p+1, h, t]
 *   x[d0 + 2p+1, h, t]' = x0 sin + x1 cos     // d0 = head_dim - rotary_dim; inverse: sin -> -sin
 *
 * x is BF16 [head_dim, heads, T] (rotated in place); positions is I32 [T] (contiguous). Only the
 * last rotary_dim dims change; the rest of the tensor is untouched. The Op evaluates the
 * rotation in FP32 from the represented BF16 values and the FP64-computed angle, and rounds
 * each rotated value once to BF16; its oracle is the same formula in FP64.
 * rotary_dim is even and <= head_dim; theta, factor are finite (factor >= 1); when
 * original_max_positions > 0 the YaRN ramp applies (beta_fast, beta_slow finite).
 */
void rope_interleaved(const Tensor& positions, Tensor& x, std::int32_t head_dim,
                      std::int32_t heads, std::int32_t rotary_dim, float theta, float factor,
                      std::int32_t original_max_positions, float beta_fast, float beta_slow,
                      bool inverse);

}  // namespace infernix::ops
