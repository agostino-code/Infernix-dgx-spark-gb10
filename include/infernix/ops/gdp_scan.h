#pragma once

// infernix::ops - Native V=64 Gated DeltaProduct (GDP) preparation, scan, and multi-layer
// speculative kept-prefix replay (NemoChonk).

#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace infernix::ops {

struct GdpScanConfig {
    std::int32_t heads        = 24;
    std::int32_t key_dim      = 128;
    std::int32_t value_dim    = 64;
    std::int32_t householder  = 3;
    float decay_lower_bound   = 0.0F;
    bool has_decay_lower_bound = false;
    float q_scale             = 0.08838834764831845F; // 1 / sqrt(128)
};

// Prepare L2-normalized q/k (FP32) and decay = exp(g), beta = sigmoid(b) (FP32) in a single launch.
// Inputs: qc BF16 [K, heads, T], kc BF16 [K, heads*H, T], a BF16 [heads, T],
//         beta_logits BF16 [heads*H, T], a_log BF16 [heads], dt_bias BF16 [heads].
// Outputs: q_norm FP32 [K, heads, T], k_norm FP32 [K, heads*H, T],
//          decay FP32 [heads, T], beta FP32 [heads*H, T].
void gdp_prepare_native(const GdpScanConfig& cfg, const Tensor& qc, const Tensor& kc,
                        const Tensor& a, const Tensor& beta_logits, const Tensor& a_log,
                        const Tensor& dt_bias, Tensor& q_norm, Tensor& k_norm, Tensor& decay,
                        Tensor& beta, cudaStream_t stream = nullptr);

// Run native V=64 Gated DeltaProduct recurrence over T tokens.
// `ssm_in` and `ssm_out` are FP32 [K=128, V=64, heads] (may alias for in-place update).
// `v` is BF16 [V=64, heads*H, T]. `out` is BF16 [V=64, heads, T] (may be null to update state only).
void gdp_scan_native(const GdpScanConfig& cfg, const Tensor& q_norm, const Tensor& k_norm,
                     const Tensor& v, const Tensor& decay, const Tensor& beta,
                     const Tensor& ssm_in, Tensor& ssm_out, Tensor* out,
                     cudaStream_t stream = nullptr);

// Replay the kept prefix (`kept` tokens out of a `window_stride`-token record) across `layers`
// independent GDP layers in ONE kernel launch, updating each layer's live FP32 [K=128, V=64, heads]
// state in place via `ssm_ptrs` (device U64[layers]).
void gdp_commit_multilayer(const GdpScanConfig& cfg, std::int32_t layers, std::int32_t kept,
                           std::int32_t window_stride, const void* k_norm_rec, const void* v_rec,
                           const void* decay_rec, const void* beta_rec,
                           const std::uint64_t* ssm_ptrs, cudaStream_t stream = nullptr);

// Commit the 3-tap causal conv states across `layers` GDP layers from the recorded pre-conv
// window inputs (`in_rec` BF16 [width, window_stride, layers]) in one launch.
void gdp_conv_commit_multilayer(std::int32_t layers, std::int32_t width, std::int32_t taps,
                                std::int32_t kept, std::int32_t window_stride,
                                const void* in_rec, const std::uint64_t* state_ptrs,
                                cudaStream_t stream = nullptr);

} // namespace infernix::ops
