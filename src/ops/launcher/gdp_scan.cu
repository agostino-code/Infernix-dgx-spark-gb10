#include "ops/launcher/gdp_scan.h"

#include "core/device.h"
#include "ops/kernel/gdp_scan.cuh"

#include <stdexcept>

namespace infernix::ops::detail {

void gdp_prepare_native_launch(const GdpScanConfig& cfg, const Tensor& qc, const Tensor& kc,
                               const Tensor& a, const Tensor& beta_logits, const Tensor& a_log,
                               const Tensor& dt_bias, Tensor& q_norm, Tensor& k_norm,
                               Tensor& decay, Tensor& beta, cudaStream_t stream) {
    const std::int32_t tokens = a.ne[1];
    if (tokens <= 0) return;
    gdp_prepare_native_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(qc.data),
        static_cast<const __nv_bfloat16*>(kc.data),
        static_cast<const __nv_bfloat16*>(a.data),
        static_cast<const __nv_bfloat16*>(beta_logits.data),
        static_cast<const __nv_bfloat16*>(a_log.data),
        static_cast<const __nv_bfloat16*>(dt_bias.data),
        static_cast<float*>(q_norm.data),
        static_cast<float*>(k_norm.data),
        static_cast<float*>(decay.data),
        static_cast<float*>(beta.data),
        cfg.heads, cfg.householder, cfg.decay_lower_bound, cfg.has_decay_lower_bound);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_scan_native_launch(const GdpScanConfig& cfg, const Tensor& q_norm, const Tensor& k_norm,
                            const Tensor& v, const Tensor& decay, const Tensor& beta,
                            const Tensor& ssm_in, Tensor& ssm_out, Tensor* out,
                            cudaStream_t stream) {
    const std::int32_t tokens = decay.ne[1];
    if (tokens <= 0) return;
    auto* out_ptr = out != nullptr ? static_cast<__nv_bfloat16*>(out->data) : nullptr;
    if (tokens >= 16 && (cfg.value_dim % 16) == 0 && cfg.householder == 3) {
        const unsigned blocks = static_cast<unsigned>(cfg.heads * (cfg.value_dim / 16));
        gdp_scan_prefill_chunked_kernel<3><<<blocks, 256, 0, stream>>>(
            static_cast<const float*>(q_norm.data),
            static_cast<const float*>(k_norm.data),
            static_cast<const __nv_bfloat16*>(v.data),
            static_cast<const float*>(decay.data),
            static_cast<const float*>(beta.data),
            static_cast<const float*>(ssm_in.data),
            static_cast<float*>(ssm_out.data),
            out_ptr, cfg.heads, cfg.value_dim, tokens, cfg.q_scale);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int32_t total_rows = cfg.heads * cfg.value_dim;
    const unsigned blocks =
        static_cast<unsigned>((total_rows + gdp_scan_detail::kScanWarps - 1) /
                              gdp_scan_detail::kScanWarps);
    constexpr unsigned threads = static_cast<unsigned>(gdp_scan_detail::kScanWarps * 32);
    const auto launch = [&](auto kernel) {
        kernel<<<blocks, threads, 0, stream>>>(
            static_cast<const float*>(q_norm.data),
            static_cast<const float*>(k_norm.data),
            static_cast<const __nv_bfloat16*>(v.data),
            static_cast<const float*>(decay.data),
            static_cast<const float*>(beta.data),
            static_cast<const float*>(ssm_in.data),
            static_cast<float*>(ssm_out.data),
            out_ptr, cfg.heads, cfg.value_dim, tokens, cfg.q_scale);
    };
    switch (cfg.householder) {
    case 1: launch(gdp_scan_native_kernel<1>); break;
    case 2: launch(gdp_scan_native_kernel<2>); break;
    case 3: launch(gdp_scan_native_kernel<3>); break;
    case 4: launch(gdp_scan_native_kernel<4>); break;
    default: throw std::invalid_argument("gdp_scan_native: householder must be in [1, 4]");
    }
    CUDA_CHECK(cudaGetLastError());
}

void gdp_commit_multilayer_launch(const GdpScanConfig& cfg, std::int32_t layers,
                                  std::int32_t kept, std::int32_t window_stride,
                                  const void* k_norm_rec, const void* v_rec, const void* decay_rec,
                                  const void* beta_rec, const std::uint64_t* ssm_ptrs,
                                  cudaStream_t stream) {
    if (layers <= 0 || kept <= 0) return;
    const std::int32_t total_rows = cfg.heads * cfg.value_dim;
    const unsigned blocks_x =
        static_cast<unsigned>((total_rows + gdp_scan_detail::kScanWarps - 1) /
                              gdp_scan_detail::kScanWarps);
    const dim3 grid(blocks_x, static_cast<unsigned>(layers));
    constexpr unsigned threads = static_cast<unsigned>(gdp_scan_detail::kScanWarps * 32);
    const auto launch = [&](auto kernel) {
        kernel<<<grid, threads, 0, stream>>>(
            static_cast<const float*>(k_norm_rec),
            static_cast<const __nv_bfloat16*>(v_rec),
            static_cast<const float*>(decay_rec),
            static_cast<const float*>(beta_rec),
            ssm_ptrs, cfg.heads, cfg.value_dim, kept, window_stride);
    };
    switch (cfg.householder) {
    case 1: launch(gdp_commit_multilayer_kernel<1>); break;
    case 2: launch(gdp_commit_multilayer_kernel<2>); break;
    case 3: launch(gdp_commit_multilayer_kernel<3>); break;
    case 4: launch(gdp_commit_multilayer_kernel<4>); break;
    default: throw std::invalid_argument("gdp_commit_multilayer: householder must be in [1, 4]");
    }
    CUDA_CHECK(cudaGetLastError());
}

void gdp_conv_commit_multilayer_launch(std::int32_t layers, std::int32_t width, std::int32_t taps,
                                       std::int32_t kept, std::int32_t window_stride,
                                       const void* in_rec, const std::uint64_t* state_ptrs,
                                       cudaStream_t stream) {
    if (layers <= 0 || kept <= 0 || width <= 0 || taps <= 1) return;
    const dim3 grid(static_cast<unsigned>((width + 255) / 256), static_cast<unsigned>(layers));
    gdp_conv_commit_multilayer_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(in_rec), state_ptrs, width, taps, kept, window_stride);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
