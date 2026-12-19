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
    CUDA_CHECK(pdl::launch_consumer(cfg, wide_residual_read_kernel<kThreads>,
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
    const std::int64_t n = streams.numel();
    const std::uint32_t blocks = static_cast<std::uint32_t>((n + kThreads - 1) / kThreads);
    const pdl::LaunchConfig cfg{dim3(blocks), dim3(kThreads), 0, stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, wide_residual_write_kernel<kThreads>,
                                    static_cast<const __nv_bfloat16*>(streams.data),
                                    static_cast<const __nv_bfloat16*>(update.data),
                                    static_cast<const __nv_bfloat16*>(write_logit.data),
                                    static_cast<const __nv_bfloat16*>(retention_logit.data),
                                    static_cast<__nv_bfloat16*>(out.data), streams.ne[0],
                                    streams_count, max_forget, n));
}

} // namespace infernix::ops::detail
