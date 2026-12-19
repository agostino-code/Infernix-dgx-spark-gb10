#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace infernix::ops {

/**
 * NemoChonk DSA sparse MQA attention (reference `sparse_mqa.py`): for every query column t and
 * query head h, over the selected KV rows `idx[j, t]` (ascending, -1 padded):
 *
 *   score[j]   = scale * sum_d fp32(q[d, h, t]) * fp32(k[d, idx[j, t]])       // idx < 0 selects nothing
 *   m          = max_j score[j]
 *   p[j]       = exp(score[j] - m)
 *   l          = sum_j p[j]
 *   out[d,h,t] = bf16( (sum_j p[j] * fp32(v[d, idx[j, t]])) / l )              // 0 when l == 0
 *
 * q/out are contiguous BF16 [D, H, T]; k/v are contiguous BF16 [D, n] (single KV head); idx is
 * contiguous I32 [K, T] with values in [0, n) or -1. All arithmetic is FP32 from the represented
 * BF16 inputs; the output is rounded once to BF16. scale finite; K > 0; T > 0; n > 0.
 */
void dsa_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& idx,
                   Tensor& out, float scale, cudaStream_t stream = nullptr);

} // namespace infernix::ops
