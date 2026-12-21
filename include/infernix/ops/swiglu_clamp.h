#pragma once

#include "core/tensor.h"

#include <cstdint>

namespace infernix::ops {

/**
 * DeepSeek-V4.1 clamped SwiGLU (design §4; ds41_ref.py `Layer.moe`: swiglu_limit 10):
 *
 *   g'   = min(g, limit)
 *   u'   = clamp(u, -limit, limit)
 *   out  = bf16( silu(g') * u' ) = bf16( (g' / (1 + exp(-g'))) * u' )
 *
 * gate, up and out are same-shaped contiguous BF16 tensors [I, T] (the shared expert's or a routed
 * expert's intermediate width I = 2304). The arithmetic is FP32 from the represented BF16 values
 * and the output is rounded once to BF16; the oracle is the formula in FP64. limit > 0 and
 * finite. out must not overlap gate or up.
 */
void swiglu_clamp(const Tensor& gate, const Tensor& up, Tensor& out, float limit);

}  // namespace infernix::ops
