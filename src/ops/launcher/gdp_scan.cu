#include "ops/launcher/gdp_scan.h"

#include "core/device.h"
#include "ops/kernel/gdp_scan.cuh"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

int gdp_wy48_mode() {
    // -1: disabled (INFERNIX_GDP_WY48=0), 0: default (enabled for T >= 128), 1: forced (T >= 16)
    static const int mode = [] {
        const char* s = std::getenv("INFERNIX_GDP_WY48");
        if (s == nullptr || s[0] == '\0') return 0;
        if (s[0] == '0') return -1;
        if (s[0] == '1') return 1;
        return 0;
    }();
    return mode;
}

} // namespace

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
                            cudaStream_t stream, WorkspaceArena* workspace) {
    const std::int32_t tokens = decay.ne[1];
    if (tokens <= 0) return;
    auto* out_ptr = out != nullptr ? static_cast<__nv_bfloat16*>(out->data) : nullptr;

    const int wy_mode = gdp_wy48_mode();
    const bool use_wy48 =
        (workspace != nullptr) && (wy_mode >= 0) &&
        ((wy_mode == 1 && tokens >= 16) || tokens >= 128) &&
        cfg.key_dim == gdp_wy48_detail::kQkDim &&
        cfg.value_dim == gdp_wy48_detail::kValueDim &&
        cfg.householder == gdp_wy48_detail::kHouseholders;

    if (use_wy48) {
        constexpr std::size_t kPrepSmem = sizeof(gdp_wy48_detail::Wy48PrepShared);
        constexpr std::size_t kScanSmem = sizeof(gdp_wy48_detail::Wy48ScanShared);
        static const bool configured = [] {
            CUDA_CHECK(cudaFuncSetAttribute(gdp_wy48_prep_kernel<false>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(kPrepSmem)));
            CUDA_CHECK(cudaFuncSetAttribute(gdp_wy48_prep_kernel<true>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(kPrepSmem)));
            CUDA_CHECK(cudaFuncSetAttribute(gdp_wy48_scan_kernel,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(kScanSmem)));
            return true;
        }();
        (void)configured;

        // Sub-chunk at 256 tokens (~13.8 MiB for 24 heads < GB10 24 MiB L2; 384 CTAs = 8 waves).
        constexpr std::int32_t kSubTokens = 256;
        const auto* q_base     = static_cast<const float*>(q_norm.data);
        const auto* k_base     = static_cast<const float*>(k_norm.data);
        const auto* v_base     = static_cast<const __nv_bfloat16*>(v.data);
        const auto* decay_base = static_cast<const float*>(decay.data);
        const auto* beta_base  = static_cast<const float*>(beta.data);
        const auto* s_in_ptr   = static_cast<const float*>(ssm_in.data);
        auto* s_out_ptr        = static_cast<float*>(ssm_out.data);
        const std::int64_t kh_stride = static_cast<std::int64_t>(cfg.heads) * cfg.householder;

        for (std::int32_t off = 0; off < tokens; off += kSubTokens) {
            const std::int32_t sub        = std::min(kSubTokens, tokens - off);
            const std::int32_t num_chunks = (sub + gdp_wy48_detail::kChunkTokens - 1) /
                                            gdp_wy48_detail::kChunkTokens;
            auto scope = workspace->scope();
            const std::int64_t ws_bytes =
                static_cast<std::int64_t>(cfg.heads) * num_chunks *
                static_cast<std::int64_t>(sizeof(gdp_wy48_detail::Wy48ChunkEntry));
            Tensor ws_buf = workspace->alloc(DType::U8, {static_cast<std::int32_t>(ws_bytes)});
            auto* ws_entries = static_cast<gdp_wy48_detail::Wy48ChunkEntry*>(ws_buf.data);

            gdp_wy48_prep_kernel<false><<<dim3(static_cast<unsigned>(num_chunks),
                                               static_cast<unsigned>(cfg.heads)),
                                          gdp_wy48_detail::kThreads, kPrepSmem, stream>>>(
                q_base + static_cast<std::int64_t>(off) * cfg.heads * gdp_wy48_detail::kQkDim,
                k_base + static_cast<std::int64_t>(off) * kh_stride * gdp_wy48_detail::kQkDim,
                v_base + static_cast<std::int64_t>(off) * kh_stride * gdp_wy48_detail::kValueDim,
                decay_base + static_cast<std::int64_t>(off) * cfg.heads,
                beta_base + static_cast<std::int64_t>(off) * kh_stride,
                nullptr, nullptr, 0.0F, false,
                ws_entries, cfg.heads, sub, num_chunks);
            CUDA_CHECK(cudaGetLastError());

            const float* cur_s_in = (off == 0) ? s_in_ptr : s_out_ptr;
            __nv_bfloat16* cur_out =
                out_ptr != nullptr
                    ? (out_ptr + static_cast<std::int64_t>(off) * cfg.heads * gdp_wy48_detail::kValueDim)
                    : nullptr;
            gdp_wy48_scan_kernel<<<dim3(static_cast<unsigned>(cfg.heads), 4U),
                                   gdp_wy48_detail::kThreads, kScanSmem, stream>>>(
                ws_entries, cur_s_in, s_out_ptr, cur_out, cfg.heads, sub, num_chunks, cfg.q_scale);
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }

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

void gdp_prefill_fused_native_launch(const GdpScanConfig& cfg, const Tensor& qc, const Tensor& kc,
                                     const Tensor& v, const Tensor& a, const Tensor& beta_logits,
                                     const Tensor& a_log, const Tensor& dt_bias,
                                     const Tensor& ssm_in, Tensor& ssm_out, Tensor& out,
                                     WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t tokens = a.ne[1];
    if (tokens <= 0) return;

    const int wy_mode = gdp_wy48_mode();
    const bool use_wy48 =
        (wy_mode >= 0) && ((wy_mode == 1 && tokens >= 16) || tokens >= 128) &&
        cfg.key_dim == gdp_wy48_detail::kQkDim &&
        cfg.value_dim == gdp_wy48_detail::kValueDim &&
        cfg.householder == gdp_wy48_detail::kHouseholders;

    if (!use_wy48) {
        auto scope = workspace.scope();
        Tensor q_norm = workspace.alloc(DType::FP32, {cfg.key_dim, cfg.heads, tokens});
        Tensor k_norm =
            workspace.alloc(DType::FP32, {cfg.key_dim, cfg.heads * cfg.householder, tokens});
        Tensor decay = workspace.alloc(DType::FP32, {cfg.heads, tokens});
        Tensor beta  = workspace.alloc(DType::FP32, {cfg.heads * cfg.householder, tokens});
        gdp_prepare_native_launch(cfg, qc, kc, a, beta_logits, a_log, dt_bias, q_norm, k_norm,
                                  decay, beta, stream);
        gdp_scan_native_launch(cfg, q_norm, k_norm, v, decay, beta, ssm_in, ssm_out, &out, stream,
                               &workspace);
        return;
    }

    constexpr std::size_t kPrepSmem = sizeof(gdp_wy48_detail::Wy48PrepShared);
    constexpr std::size_t kScanSmem = sizeof(gdp_wy48_detail::Wy48ScanShared);
    static const bool configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(gdp_wy48_prep_kernel<true>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(kPrepSmem)));
        CUDA_CHECK(cudaFuncSetAttribute(gdp_wy48_scan_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(kScanSmem)));
        return true;
    }();
    (void)configured;

    // 256 tokens -> ~13.8 MiB workspace for 24 heads (< GB10 24 MiB L2) & 384 CTAs = 8 waves.
    constexpr std::int32_t kSubTokens = 256;
    const auto* qc_base  = static_cast<const __nv_bfloat16*>(qc.data);
    const auto* kc_base  = static_cast<const __nv_bfloat16*>(kc.data);
    const auto* v_base   = static_cast<const __nv_bfloat16*>(v.data);
    const auto* a_base   = static_cast<const __nv_bfloat16*>(a.data);
    const auto* bl_base  = static_cast<const __nv_bfloat16*>(beta_logits.data);
    const auto* alog_ptr = static_cast<const __nv_bfloat16*>(a_log.data);
    const auto* dtb_ptr  = static_cast<const __nv_bfloat16*>(dt_bias.data);
    const auto* s_in_ptr = static_cast<const float*>(ssm_in.data);
    auto* s_out_ptr      = static_cast<float*>(ssm_out.data);
    auto* out_ptr        = static_cast<__nv_bfloat16*>(out.data);
    const std::int64_t kh_stride = static_cast<std::int64_t>(cfg.heads) * cfg.householder;

    for (std::int32_t off = 0; off < tokens; off += kSubTokens) {
        const std::int32_t sub        = std::min(kSubTokens, tokens - off);
        const std::int32_t num_chunks = (sub + gdp_wy48_detail::kChunkTokens - 1) /
                                        gdp_wy48_detail::kChunkTokens;
        auto scope = workspace.scope();
        const std::int64_t ws_bytes =
            static_cast<std::int64_t>(cfg.heads) * num_chunks *
            static_cast<std::int64_t>(sizeof(gdp_wy48_detail::Wy48ChunkEntry));
        Tensor ws_buf    = workspace.alloc(DType::U8, {static_cast<std::int32_t>(ws_bytes)});
        auto* ws_entries = static_cast<gdp_wy48_detail::Wy48ChunkEntry*>(ws_buf.data);

        gdp_wy48_prep_kernel<true><<<dim3(static_cast<unsigned>(num_chunks),
                                          static_cast<unsigned>(cfg.heads)),
                                     gdp_wy48_detail::kThreads, kPrepSmem, stream>>>(
            qc_base + static_cast<std::int64_t>(off) * cfg.heads * gdp_wy48_detail::kQkDim,
            kc_base + static_cast<std::int64_t>(off) * kh_stride * gdp_wy48_detail::kQkDim,
            v_base + static_cast<std::int64_t>(off) * kh_stride * gdp_wy48_detail::kValueDim,
            a_base + static_cast<std::int64_t>(off) * cfg.heads,
            bl_base + static_cast<std::int64_t>(off) * kh_stride,
            alog_ptr, dtb_ptr, cfg.decay_lower_bound, cfg.has_decay_lower_bound,
            ws_entries, cfg.heads, sub, num_chunks);
        CUDA_CHECK(cudaGetLastError());

        const float* cur_s_in  = (off == 0) ? s_in_ptr : s_out_ptr;
        __nv_bfloat16* cur_out =
            out_ptr + static_cast<std::int64_t>(off) * cfg.heads * gdp_wy48_detail::kValueDim;
        gdp_wy48_scan_kernel<<<dim3(static_cast<unsigned>(cfg.heads), 4U),
                               gdp_wy48_detail::kThreads, kScanSmem, stream>>>(
            ws_entries, cur_s_in, s_out_ptr, cur_out, cfg.heads, sub, num_chunks, cfg.q_scale);
        CUDA_CHECK(cudaGetLastError());
    }
}

void gdp_scan_batched_lanes_launch(const GdpScanConfig& cfg, std::int32_t lanes,
                                   std::int32_t tokens_per_lane, const Tensor& q_norm,
                                   const Tensor& k_norm, const Tensor& v, const Tensor& decay,
                                   const Tensor& beta, const std::uint64_t* ssm_in_ptrs,
                                   const std::uint64_t* ssm_out_ptrs, Tensor& out,
                                   cudaStream_t stream) {
    const std::int32_t total_rows = cfg.heads * cfg.value_dim;
    const unsigned blocks_x =
        static_cast<unsigned>((total_rows + gdp_scan_detail::kScanWarps - 1) /
                              gdp_scan_detail::kScanWarps);
    const dim3 grid(blocks_x, static_cast<unsigned>(lanes));
    constexpr unsigned threads = static_cast<unsigned>(gdp_scan_detail::kScanWarps * 32);
    const auto launch = [&](auto kernel) {
        kernel<<<grid, threads, 0, stream>>>(
            static_cast<const float*>(q_norm.data),
            static_cast<const float*>(k_norm.data),
            static_cast<const __nv_bfloat16*>(v.data),
            static_cast<const float*>(decay.data),
            static_cast<const float*>(beta.data),
            ssm_in_ptrs, ssm_out_ptrs,
            static_cast<__nv_bfloat16*>(out.data),
            cfg.heads, cfg.value_dim, tokens_per_lane, cfg.q_scale);
    };
    switch (cfg.householder) {
    case 1: launch(gdp_scan_batched_lanes_kernel<1>); break;
    case 2: launch(gdp_scan_batched_lanes_kernel<2>); break;
    case 3: launch(gdp_scan_batched_lanes_kernel<3>); break;
    case 4: launch(gdp_scan_batched_lanes_kernel<4>); break;
    default: throw std::invalid_argument("gdp_scan_batched_lanes: householder must be in [1, 4]");
    }
    CUDA_CHECK(cudaGetLastError());
}

void gdp_conv1d_silu_batched_lanes_launch(std::int32_t lanes, std::int32_t tokens_per_lane,
                                          const Tensor& x, const Tensor& weight,
                                          const std::uint64_t* state_ptrs,
                                          const std::uint64_t* rec_ptrs, Tensor& out,
                                          cudaStream_t stream) {
    const std::int32_t width = x.ne[0];
    const dim3 grid(static_cast<unsigned>((width + 255) / 256), static_cast<unsigned>(lanes));
    gdp_conv1d_silu_batched_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(weight.data),
        state_ptrs, rec_ptrs,
        static_cast<__nv_bfloat16*>(out.data),
        width, tokens_per_lane);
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
