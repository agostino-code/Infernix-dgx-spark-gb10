#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cstdint>

namespace infernix::ops {

/**
 * NemoChonk MoE router (reference `moe.py` `sigmoid_bias_topk`). For every token column t:
 *
 *   logit[n, t]   = sum_k gate[k, n] * x[k, t]                 // FP32 from the BF16 operands
 *   sc[n, t]      = sigmoid(logit[n, t])                        // FP32
 *   selector[n,t] = sc[n, t] + bias[n]                          // score-space load-balance bias
 *   idx[j, t]     = the top topk experts by selector (descending; ties: lower expert id)
 *   wt[j, t]      = sc[idx[j, t], t] / (sum_j sc[idx[j, t], t]) * route_scale
 *
 * `x` BF16 [K, T]; `gate` BF16 [K, N] (row-major [N, K] storage: expert n's row is K
 * contiguous); `bias` FP32 [N]; `idx` I32 [topk, T]; `wt` FP32 [topk, T]. The selection is exact
 * on the FP32 selectors. topk > 0, topk <= experts; route_scale finite.
 * `workspace` supplies the FP32 scores [experts, T].
 * `mass_cap` (in [0, 0.85); default 0 = exact top-k) optionally drops lowest-score tail slots up
 * to that fraction of total top-k score mass (renormalizing kept weights to `route_scale`).
 * `out_topk` (0 = topk, else in [1, topk]) compacts surviving experts into `[out_topk, T]`.
 */
inline constexpr float kSigmoidRouterMaxMassCap = 0.85F;

void sigmoid_router(const Tensor& x, const Tensor& gate, const Tensor& bias, Tensor& idx,
                    Tensor& wt, std::int32_t experts, std::int32_t topk, float route_scale,
                    WorkspaceArena& workspace, cudaStream_t stream = nullptr,
                    bool allow_mma = true, float mass_cap = 0.0F,
                    std::int32_t out_topk = 0);

} // namespace infernix::ops
