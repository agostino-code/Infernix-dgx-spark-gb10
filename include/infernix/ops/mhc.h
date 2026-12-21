#pragma once

#include "core/arena.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

/**
 * Multi-head hyper-connection (mHC) residual — DeepSeek-V4.1 (DeepInfer `v4_modules/mhc_ops.py` +
 * `mhc_modeling.py`, TileKernels `mhc/`; model config `hc_mult`, `hc_sinkhorn_iters`, `hc_eps`).
 *
 * The residual trunk R holds S = 4 streams of H = 5120 features per column, stream-major:
 * R[s*H + d, t] is feature d of stream s (contiguous [S*H, T]). Each sublayer (attn, ffn) owns a
 * FP32 projection `fn` [2*S + S*S, S*H] (24 rows for S = 4) that folds the prenorm RMSNorm weight,
 * three FP32 scales `scale` and 24 FP32 biases `base` (the HF mHC parameters, stored FP32):
 *
 *   xf[t, w]      = R[w, t]                                  // FP32 from BF16
 *   rms[t]        = rsqrt(mean_w(xf[t, w]^2) + norm_eps)     // ridge RMSNorm over S*H
 *   mixes[i, t]   = (sum_w fn[i, w] * xf[t, w]) * rms[t]     // [24, T], i < 24 = 2*S + S*S
 *   pre[s, t]     = sigmoid(mixes[s, t] * scale[0] + base[s]) + pre_eps
 *   post[s, t]    = sigmoid(mixes[S + s, t] * scale[1] + base[S + s]) * post_mult
 *   comb[j, k, t] = mixes[2*S + j*S + k, t] * scale[2] + base[2*S + j*S + k]
 *   P             = sinkhorn_single_pass(comb, sinkhorn_iters, sinkhorn_eps)
 *
 *   hc_pre:   out[d, t]       = sum_s pre[s, t] * R[s*H + d, t]                    -> BF16 [H, T]
 *   hc_post:  out[k*H + d, t] = post[k, t] * f[d, t] + sum_j P[j, k, t] * R[j*H + d, t] -> BF16 [S*H, T]
 *
 * The Sinkhorn pass is the TileKernels `mhc_sinkhorn_fwd` one: softmax over k then + eps; divide
 * by the column sum (over j) + eps; then (sinkhorn_iters - 1) times: divide by the row sum (over
 * k) + eps, then by the column sum (over j) + eps.
 *
 * DeepSeek-V4.1 uses the *shifted* variant (`hc_shifted`, the DeepInfer default true): the pre mix
 * computed for one sublayer is applied to the next sublayer's trunk input (the first sublayer
 * uses the identity pre [1, 0, 0, 0]), and the last sublayer's pre collapses the trunk before
 * the output norm; there is no separate HC head. Those are model-composition facts; the Ops
 * below implement the closed per-sublayer arithmetic.
 *
 * Every Op evaluates in FP32 from the represented BF16 inputs and the FP32 parameters, and rounds
 * each output once. Its oracle is the formula in FP64.
 */

/// The mixing coefficients of one sublayer from the trunk. residual is BF16 [S*H, T] (stream
/// major), fn FP32 [24, S*H] (row-major [C, K]: fn[i*width + w]), scale FP32 [3], base FP32 [24].
/// Writes pre FP32 [S, T] (pre[s + S*t]), post FP32 [S, T] and comb FP32 [S*S, T] with the
/// Sinkhorn-normalised P: comb[(j*S + k) + S*S*t] = P[j, k, t]. streams must be 4;
/// norm_eps, sinkhorn_eps > 0; sinkhorn_iters > 0; post_mult finite.
// `workspace` supplies the [split, T, 25] FP32 partial sums the few-column split uses.
void mhc_mixes(const Tensor& residual, const Tensor& fn, const Tensor& scale, const Tensor& base,
               Tensor& pre, Tensor& post, Tensor& comb, std::uint32_t streams, float norm_eps,
               float pre_eps, float post_mult, std::uint32_t sinkhorn_iters, float sinkhorn_eps,
               WorkspaceArena& workspace);

/// The pre apply: out[d, t] = sum_s pre[s, t] * R[s*H + d, t] (BF16 [H, T] from residual BF16
/// [S*H, T] and pre FP32 [S, T], pre[s + S*t]); streams must be 4.
void mhc_pre_apply(const Tensor& residual, const Tensor& pre, Tensor& out, std::uint32_t streams);

/// The post apply: out[k*H + d, t] = post[k, t] * f[d, t] + sum_j P[j, k, t] * R[j*H + d, t] (BF16
/// [S*H, T] from f BF16 [H, T], residual BF16 [S*H, T], post FP32 [S, T] and comb FP32 [S*S, T]
/// with comb[(j*S + k) + S*S*t] = P[j, k, t]); streams must be 4. Output must not alias f,
/// residual, post or comb.
void mhc_post(const Tensor& f, const Tensor& residual, const Tensor& post, const Tensor& comb,
              Tensor& out, std::uint32_t streams);

}  // namespace infernix::ops
