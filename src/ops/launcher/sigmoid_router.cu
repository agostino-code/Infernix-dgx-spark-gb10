// infernix::ops - NemoChonk sigmoid router launcher.
#include "ops/launcher/sigmoid_router.h"

#include "ops/kernel/sigmoid_router.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void sigmoid_router_launch(const Tensor& x, const Tensor& gate, const Tensor& bias, const Tensor& scores,
                           Tensor& idx, Tensor& wt, std::int32_t k, std::int32_t experts,
                           std::int32_t topk, float route_scale, cudaStream_t stream) {
    constexpr std::int32_t kThreads = 256;
    const std::int32_t tokens = x.ne[1];
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(tokens)), dim3(kThreads), 0, stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, sigmoid_router_kernel,
                                    static_cast<const __nv_bfloat16*>(x.data),
                                    static_cast<const __nv_bfloat16*>(gate.data),
                                    static_cast<const float*>(bias.data),
                                    static_cast<float*>(scores.data),
                                    static_cast<std::int32_t*>(idx.data),
                                    static_cast<float*>(wt.data), k, experts, topk, route_scale));
}

} // namespace infernix::ops::detail
