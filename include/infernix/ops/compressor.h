#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cstdint>

namespace infernix::ops {

/**
 * DeepSeek-V4.1 compressed-KV compressor (design §4; ds41_ref.py `Layer.compressor`). The
 * compressor builds the compressed KV entries of the kv-source layers (2, 8, 14 at ratio 2 with
 * the gate; 20 at ratio 1 without) from the attention input x:
 *
 *   ratio 1:  z[d, t]   = sum_k wkv[d, k] * x[k, t]
 *             out[d, t] = bf16( norm[d] * z[d, t] * rsqrt(mean_d z[d, t]^2 + eps) )
 *   ratio 2:  z_kv[d, t] = sum_k wkv[d, k] * x[k, t]
 *             z_sc[d, t] = sum_k wgate[d, k] * x[k, t]
 *             sm[i, d]   = softmax_i(z_sc[d, g*r + i])                  // per feature d
 *             z[d, g]    = sum_i sm[i, d] * z_kv[d, g*r + i]
 *             out[d, g]  = bf16( norm[d] * z[d, g] * rsqrt(mean_d z[d, g]^2 + eps) )
 *
 * x is BF16 [K, s] (K = 5120, contiguous with K fastest), wkv/wgate are BF16 [K, 512] weights
 * (row d holds K contiguous), norm is BF16 [512], out is BF16 [512, s / ratio]. s must be a
 * multiple of ratio; ratio is 1 or 2. The compressor is FP32 end to end and rounds the output once
 * to BF16; its oracle is the formula in FP64. eps > 0.
 */
// `workspace` supplies the scratch: the projections [columns, 512, 2 * ratio] FP32.
void compressor(const Tensor& x, const Tensor& wkv, const Tensor* wgate, const Tensor& norm,
                Tensor& out, std::int32_t ratio, float eps, WorkspaceArena& workspace);

}  // namespace infernix::ops
