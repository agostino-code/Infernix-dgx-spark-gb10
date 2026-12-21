#pragma once

#include "core/tensor.h"

#include <cstdint>
#include <cuda_runtime.h>

namespace infernix::ops {

/**
 * The mean over the mHC streams of the residual (DeepSeek-V4.1 DSpark capture; ds4-dfm-rs
 * ds4_ds41_draft.inc `v41_layer`, the main_hidden ring: the mean over the 4 streams of the
 * residual at the entry of the target layers):
 *
 *   out[d, t] = (1 / streams) * sum_s R[s * hidden + d, t]
 *
 * R is BF16 [streams * hidden, T] contiguous (s * hidden + d + streams * hidden * t); out is
 * FP32 [hidden, T] (d + hidden * t). The sum of four BF16 values is exact in binary32 and
 * 1/4 is a power of two, so the Op is exact: the oracle (the same mean in FP64) equals the
 * stored FP32 bit for bit. The capture is FP32 (the reference's main_hidden is FP32; an
 * intermediate BF16 rounding would flip e4m3 codes in the main_proj act_quant). streams must
 * be 4, hidden and T positive; the tensors contiguous.
 */
void hc_mean(const Tensor& residual, Tensor& out, std::uint32_t streams);

}  // namespace infernix::ops
