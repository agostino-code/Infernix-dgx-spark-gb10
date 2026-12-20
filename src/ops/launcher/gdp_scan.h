#pragma once

#include "infernix/ops/gdp_scan.h"

namespace infernix::ops::detail {

void gdp_prepare_native_launch(const GdpScanConfig& cfg, const Tensor& qc, const Tensor& kc,
                               const Tensor& a, const Tensor& beta_logits, const Tensor& a_log,
                               const Tensor& dt_bias, Tensor& q_norm, Tensor& k_norm,
                               Tensor& decay, Tensor& beta, cudaStream_t stream);

void gdp_scan_native_launch(const GdpScanConfig& cfg, const Tensor& q_norm, const Tensor& k_norm,
                            const Tensor& v, const Tensor& decay, const Tensor& beta,
                            const Tensor& ssm_in, Tensor& ssm_out, Tensor* out,
                            cudaStream_t stream);

void gdp_commit_multilayer_launch(const GdpScanConfig& cfg, std::int32_t layers,
                                  std::int32_t kept, std::int32_t window_stride,
                                  const void* k_norm_rec, const void* v_rec, const void* decay_rec,
                                  const void* beta_rec, const std::uint64_t* ssm_ptrs,
                                  cudaStream_t stream);

void gdp_conv_commit_multilayer_launch(std::int32_t layers, std::int32_t width, std::int32_t taps,
                                       std::int32_t kept, std::int32_t window_stride,
                                       const void* in_rec, const std::uint64_t* state_ptrs,
                                       cudaStream_t stream);

} // namespace infernix::ops::detail
