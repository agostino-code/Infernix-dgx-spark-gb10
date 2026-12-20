#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace infernix::ops {

/**
 * NemoChonk wide-residual read + RMSNorm (reference `wide_residual.py` `wide_reads`):
 *
 *   factor[s] = bf16( sigmoid( fp32(read_logit[s]) ) )
 *   mix[i,t]  = sum_s factor[s] * fp32(streams[s, i, t])           // FP32 accumulation, s ascending
 *   x[i,t]    = fp32( bf16(mix[i,t]) )
 *   var[t]    = sum_i x[i,t]^2 / H
 *   out[i,t]  = bf16( x[i,t] * rsqrt(var[t] + eps) * fp32(weight[i]) )
 *
 * `streams` is BF16 [H, S, T] (the residual streams, stream s at [s*H, (s+1)*H) of the [S*H, T]
 * feature-major view); `read_logit` BF16 [S]; `weight` BF16 [H]; `out` BF16 [H, T]. All
 * contiguous. S in [1, 8].
 */
void wide_residual_read(const Tensor& streams, const Tensor& read_logit, const Tensor& weight,
                        float eps, std::int32_t streams_count, Tensor& out,
                        cudaStream_t stream = nullptr);

/**
 * NemoChonk wide-residual write (reference `WideResidualConnection.write` / the fused kernel):
 *
 *   write[s]     = 2 * sigmoid( fp32(write_logit[s]) )
 *   retention[s] = 1 - max_forget * sigmoid( -fp32(retention_logit[s]) )
 *   out[s, i, t] = bf16( fma( fp32(update[i,t]), write[s], fp32(streams[s, i, t]) * retention[s] ) )
 *
 * `streams`/`out` BF16 [H, S, T], `update` BF16 [H, T], `write_logit`/`retention_logit` BF16 [S].
 * The factors are FP32 (the reference's fused CUDA kernel does not round them); the sum uses
 * fma with the partial product rounded to FP32. `out` may alias `streams`.
 */
void wide_residual_write(const Tensor& streams, const Tensor& update, const Tensor& write_logit,
                         const Tensor& retention_logit, float max_forget,
                         std::int32_t streams_count, Tensor& out, cudaStream_t stream = nullptr);

/**
 * Fused wide-residual write followed immediately by read+RMSNorm on the updated streams:
 * eliminates one full [H, S, T] DRAM read per call. `streams_out` may alias `streams`.
 */
void wide_residual_write_read(const Tensor& streams, const Tensor& update,
                              const Tensor& write_logit, const Tensor& retention_logit,
                              float max_forget, const Tensor& read_logit, const Tensor& weight,
                              float eps, std::int32_t streams_count, Tensor& streams_out,
                              Tensor& read_out, cudaStream_t stream = nullptr);

} // namespace infernix::ops
