// infernix::ops - DeepSeek-V4.1 MoE router launcher: the warp-per-expert scores kernel, then the
// per-token top-k selection.

#include "ops/launcher/moe_router.h"

#include "ops/kernel/moe_router.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void moe_router_launch(const Tensor& x, const Tensor& gate, const Tensor& bias, Tensor& idx,
                       Tensor& wt, const Tensor& scores, std::int32_t experts, std::int32_t topk,
                       float route_scale, std::int32_t multiprocessor_count, cudaStream_t stream) {
    (void)multiprocessor_count;
    const std::int32_t k = x.ne[0];
    const std::int32_t columns = x.ne[1];
    constexpr std::uint32_t kWarps = 32;
    const std::uint32_t blocks = (static_cast<std::uint32_t>(experts) + kWarps - 1) / kWarps;
    const pdl::LaunchConfig cfg{dim3(blocks, static_cast<std::uint32_t>(columns)),
                                dim3(kWarps * 32), 0, stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, moe_router_scores_kernel,
                                    static_cast<const __nv_bfloat16*>(x.data),
                                    static_cast<const __nv_bfloat16*>(gate.data),
                                    static_cast<float*>(scores.data), k, experts, columns));
    const std::size_t shared = static_cast<std::size_t>(experts) * sizeof(float);
    const pdl::LaunchConfig topk_cfg{dim3(static_cast<std::uint32_t>(columns)),
                                     dim3(static_cast<std::uint32_t>(experts)), shared, stream};
    CUDA_CHECK(pdl::launch_consumer(topk_cfg, moe_router_topk_kernel,
                                    static_cast<const float*>(scores.data),
                                    static_cast<const float*>(bias.data),
                                    static_cast<std::int32_t*>(idx.data),
                                    static_cast<float*>(wt.data), experts, columns, topk,
                                    route_scale));
}

}  // namespace infernix::ops::detail
