// infernix::ops - NemoChonk wide-residual launchers.
#include "ops/launcher/wide_residual.h"

#include "ops/kernel/wide_residual.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void wide_residual_read_launch(const Tensor& streams, const Tensor& read_logit, const Tensor& weight,
                               float eps, std::int32_t streams_count, Tensor& out,
                               cudaStream_t stream) {
    constexpr std::int32_t kThreads = 256;
    const std::uint32_t blocks = static_cast<std::uint32_t>(streams.ne[2]);
    const pdl::LaunchConfig cfg{dim3(blocks), dim3(kThreads), 0, stream};
    if (streams.ne[0] == 3072 && streams_count <= 8) {
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                    wide_residual_read_3072_kernel<kThreads>,
                                    static_cast<const __nv_bfloat16*>(streams.data),
                                    static_cast<const __nv_bfloat16*>(read_logit.data),
                                    static_cast<const __nv_bfloat16*>(weight.data),
                                    static_cast<__nv_bfloat16*>(out.data), streams_count, eps));
        return;
    }
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg, wide_residual_read_kernel<kThreads>,
                                    static_cast<const __nv_bfloat16*>(streams.data),
                                    static_cast<const __nv_bfloat16*>(read_logit.data),
                                    static_cast<const __nv_bfloat16*>(weight.data),
                                    static_cast<__nv_bfloat16*>(out.data), streams.ne[0],
                                    streams_count, eps));
}

void wide_residual_write_launch(const Tensor& streams, const Tensor& update, const Tensor& write_logit,
                                const Tensor& retention_logit, float max_forget,
                                std::int32_t streams_count, Tensor& out, cudaStream_t stream) {
    constexpr std::int32_t kThreads = 256;
    const std::int32_t h      = streams.ne[0];
    const std::int32_t tokens = streams.ne[2];
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>((h + kThreads - 1) / kThreads),
                                     static_cast<std::uint32_t>(tokens)),
                                dim3(kThreads), 0, stream};
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                wide_residual_write_2d_kernel<kThreads>,
                                static_cast<const __nv_bfloat16*>(streams.data),
                                static_cast<const __nv_bfloat16*>(update.data),
                                static_cast<const __nv_bfloat16*>(write_logit.data),
                                static_cast<const __nv_bfloat16*>(retention_logit.data),
                                static_cast<__nv_bfloat16*>(out.data), h, streams_count,
                                max_forget));
}

void wide_residual_write_read_launch(const Tensor& streams, const Tensor& update,
                                     const Tensor& write_logit, const Tensor& retention_logit,
                                     float max_forget, const Tensor& read_logit,
                                     const Tensor& weight, float eps, std::int32_t streams_count,
                                     Tensor& streams_out, Tensor& read_out, cudaStream_t stream) {
    if (streams.ne[0] == 3072 && streams_count <= 8) {
        constexpr std::int32_t kThreads = 256;
        const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(streams.ne[2])),
                                    dim3(kThreads), 0, stream};
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                    wide_residual_write_read_3072_kernel<kThreads>,
                                    static_cast<const __nv_bfloat16*>(streams.data),
                                    static_cast<const __nv_bfloat16*>(update.data),
                                    static_cast<const __nv_bfloat16*>(write_logit.data),
                                    static_cast<const __nv_bfloat16*>(retention_logit.data),
                                    static_cast<const __nv_bfloat16*>(read_logit.data),
                                    static_cast<const __nv_bfloat16*>(weight.data),
                                    static_cast<__nv_bfloat16*>(streams_out.data),
                                    static_cast<__nv_bfloat16*>(read_out.data),
                                    streams_count, max_forget, eps));
        return;
    }
    wide_residual_write_launch(streams, update, write_logit, retention_logit, max_forget,
                               streams_count, streams_out, stream);
    wide_residual_read_launch(streams_out, read_logit, weight, eps, streams_count, read_out,
                              stream);
}

} // namespace infernix::ops::detail
