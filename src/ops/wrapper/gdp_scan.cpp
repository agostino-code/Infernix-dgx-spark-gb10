#include "infernix/ops/gdp_scan.h"

#include "ops/launcher/gdp_scan.h"

#include <stdexcept>

namespace infernix::ops {

void gdp_prepare_native(const GdpScanConfig& cfg, const Tensor& qc, const Tensor& kc,
                        const Tensor& a, const Tensor& beta_logits, const Tensor& a_log,
                        const Tensor& dt_bias, Tensor& q_norm, Tensor& k_norm, Tensor& decay,
                        Tensor& beta, cudaStream_t stream) {
    if (cfg.key_dim != 128 || cfg.heads <= 0 || cfg.householder < 1 || cfg.householder > 4) {
        throw std::invalid_argument("gdp_prepare_native: invalid config");
    }
    detail::gdp_prepare_native_launch(cfg, qc, kc, a, beta_logits, a_log, dt_bias, q_norm, k_norm,
                                      decay, beta, stream);
}

void gdp_scan_native(const GdpScanConfig& cfg, const Tensor& q_norm, const Tensor& k_norm,
                     const Tensor& v, const Tensor& decay, const Tensor& beta,
                     const Tensor& ssm_in, Tensor& ssm_out, Tensor* out, cudaStream_t stream) {
    if (cfg.key_dim != 128 || cfg.heads <= 0 || cfg.value_dim <= 0 || cfg.householder < 1 ||
        cfg.householder > 4) {
        throw std::invalid_argument("gdp_scan_native: invalid config");
    }
    detail::gdp_scan_native_launch(cfg, q_norm, k_norm, v, decay, beta, ssm_in, ssm_out, out,
                                   stream);
}

void gdp_commit_multilayer(const GdpScanConfig& cfg, std::int32_t layers, std::int32_t kept,
                           std::int32_t window_stride, const void* k_norm_rec, const void* v_rec,
                           const void* decay_rec, const void* beta_rec,
                           const std::uint64_t* ssm_ptrs, cudaStream_t stream) {
    if (cfg.key_dim != 128 || cfg.heads <= 0 || cfg.value_dim <= 0 || cfg.householder < 1 ||
        cfg.householder > 4) {
        throw std::invalid_argument("gdp_commit_multilayer: invalid config");
    }
    detail::gdp_commit_multilayer_launch(cfg, layers, kept, window_stride, k_norm_rec, v_rec,
                                         decay_rec, beta_rec, ssm_ptrs, stream);
}

void gdp_conv_commit_multilayer(std::int32_t layers, std::int32_t width, std::int32_t taps,
                                std::int32_t kept, std::int32_t window_stride,
                                const void* in_rec, const std::uint64_t* state_ptrs,
                                cudaStream_t stream) {
    detail::gdp_conv_commit_multilayer_launch(layers, width, taps, kept, window_stride, in_rec,
                                              state_ptrs, stream);
}

} // namespace infernix::ops
