#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cstdint>

namespace infernix::ops {

/**
 * DeepSeek-V4.1 MoE router (design §4; ds41_ref.py `Layer.moe`). For every token column t:
 *
 *   logit[n, t]   = sum_k gate[k, n] * x[k, t]                       (FP32)
 *   sc[n, t]      = sqrt(softplus(logit[n, t]))                      // softplus threshold 20
 *   selector[n,t] = sc[n, t] + bias[n]
 *   idx[j, t]     = the top topk experts by selector (descending; ties: lower expert id)
 *   wt[j, t]      = sc[idx[j, t], t] / (sum_j sc[idx[j, t], t] + 1e-20) * route_scale
 *
 * x is BF16 [K, T] (K = 5120); gate is BF16 [K, N] (the router weight, N = 384 experts, row n =
 * K contiguous); bias is FP32 [N] (the router bias); idx is I32 [topk, T] (the selected experts
 * in descending selector order); wt is FP32 [topk, T]. The selection is exact on the FP32
 * selectors; the weights are FP32. Its oracle is the formula in FP64. topk > 0, topk <= experts;
 * route_scale finite.
 */
// `workspace` supplies the scratch: the scores [experts, T] FP32 (the logits' sqrt-softplus
// scores, the top-k selection's input).
void moe_router(const Tensor& x, const Tensor& gate, const Tensor& bias, Tensor& idx, Tensor& wt,
                std::int32_t experts, std::int32_t topk, float route_scale, WorkspaceArena& workspace);

}  // namespace infernix::ops
