#pragma once

#include "core/tensor.h"

namespace infernix::ops {

/**
 * DeepSeek-V4.1 sparse MLA attention (design §4; ds41_ref.py `sparse_attn`). For every query
 * position t and head h the Op gathers the selected KV rows of the sequence and computes
 *
 *   score[j]   = scale * sum_d q[d, h, t] * kv[d, idx[j, t]]       // idx < 0 selects nothing
 *   m          = max_j score[j], clamped from below at -1e30
 *   p[j]       = exp(score[j] - m)
 *   l          = sum_j p[j] + exp(sink[h] - m)                     // the learned per-head sink
 *   out[d,h,t] = bf16( (sum_j p[j] * kv[d, idx[j, t]]) / l )
 *
 * q and out are contiguous BF16 [D = 512, H = 64, T]; kv is contiguous BF16 [D, n] (the sequence's
 * window rows then its compressed rows); sink is FP32 [H]; idxs is contiguous I32 [k, T] with
 * values in [0, n) or -1. The Op keeps q, the scores, the probabilities and the weighted sum in
 * FP32 and rounds the output once to BF16; its oracle is the FP64 formula with the same mask and
 * sink. scale must be finite; k > 0; T > 0; n > 0.
 */
void sparse_attention(const Tensor& q, const Tensor& kv, const Tensor& sink, const Tensor& idxs,
                      Tensor& out, float scale);

}  // namespace infernix::ops
