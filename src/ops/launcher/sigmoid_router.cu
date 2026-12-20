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
    const std::int32_t tokens = x.ne[1];
    constexpr std::int32_t kWarps    = 8;
    constexpr std::int32_t kThreads  = 32 * kWarps;
    const std::uint32_t expert_blocks = static_cast<std::uint32_t>((experts + kWarps - 1) / kWarps);
    if (tokens >= 16 && (k & 31) == 0) {
        const pdl::LaunchConfig scores_cfg{
            dim3(static_cast<std::uint32_t>((experts + 127) / 128),
                 static_cast<std::uint32_t>((tokens + 63) / 64)),
            dim3(256), 0, stream};
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, scores_cfg,
                                    sigmoid_router_scores_mma_kernel,
                                    static_cast<const __nv_bfloat16*>(x.data),
                                    static_cast<const __nv_bfloat16*>(gate.data),
                                    static_cast<float*>(scores.data), k, experts, tokens));
    } else if ((k & 7) == 0) {
        const std::uint32_t tok_tiles = static_cast<std::uint32_t>((tokens + 3) / 4);
        const pdl::LaunchConfig scores_cfg{dim3(expert_blocks, tok_tiles), dim3(kThreads), 0, stream};
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, scores_cfg,
                                    sigmoid_router_scores_vec_kernel<kWarps>,
                                    static_cast<const __nv_bfloat16*>(x.data),
                                    static_cast<const __nv_bfloat16*>(gate.data),
                                    static_cast<float*>(scores.data), k, experts, tokens));
    } else {
        const pdl::LaunchConfig scores_cfg{dim3(expert_blocks, static_cast<std::uint32_t>(tokens)),
                                           dim3(kThreads), 0, stream};
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, scores_cfg,
                                    sigmoid_router_scores_kernel<kWarps>,
                                    static_cast<const __nv_bfloat16*>(x.data),
                                    static_cast<const __nv_bfloat16*>(gate.data),
                                    static_cast<float*>(scores.data), k, experts, tokens));
    }
    const pdl::LaunchConfig select_cfg{dim3(static_cast<std::uint32_t>(tokens)), dim3(256),
                                       static_cast<std::size_t>(experts) * sizeof(float), stream};
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, select_cfg, sigmoid_router_select_kernel,
                                    static_cast<const float*>(scores.data),
                                    static_cast<const float*>(bias.data),
                                    static_cast<std::int32_t*>(idx.data),
                                    static_cast<float*>(wt.data), experts, topk, route_scale));
}

} // namespace infernix::ops::detail
