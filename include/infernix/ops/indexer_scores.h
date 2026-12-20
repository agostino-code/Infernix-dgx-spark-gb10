#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace infernix::ops {

/**
 * DeepSeek-V4.1 sparse-attention indexer scores (design §4; ds41_ref.py `Layer.indexer`). For
 * every reachable compressed position d and query position t:
 *
 *   score[d, t] = sum_h relu( sum_i q[i, h, t] * k[i, d] ) * wts[h, t]      (h in [0, 32))
 *
 * q is the fp4-quantized index query BF16 [head_dim = 128, heads = 32, T] (the rope'd
 * wq_b output); k is the fp4-quantized index key BF16 [head_dim, n]; wts is BF16 [heads, T]
 * (the weights projection). The reference scales it by Dh^-0.5 * H^-0.5 in BF16
 * (`F.linear(x, proj) * c`), so the score uses bf16(wts * wts_scale): the program passes the
 * linear's output and the scale, and the Op reproduces that rounding. The output is FP32
 * [n, T] (the logits before the reachability mask and the top-k / candidate-block selection,
 * which the select Op applies). All arithmetic is FP32 from the represented BF16 inputs; the
 * oracle is the same formula in FP64. head_dim, heads, n, T > 0; wts_scale finite; the
 * tensors are contiguous.
 */
void indexer_scores(const Tensor& q, const Tensor& k, const Tensor& wts, Tensor& out,
                    std::int32_t heads, std::int32_t head_dim, float wts_scale,
                    cudaStream_t stream = nullptr, const Tensor* k_scales = nullptr);

}  // namespace infernix::ops
