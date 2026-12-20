// infernix::ops - DeepSeek-V4.1 indexer scores launcher (ds41_ref.py Layer.indexer).
#include "ops/launcher/indexer_scores.h"

#include "ops/kernel/indexer_scores.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void indexer_scores_launch(const Tensor& q, const Tensor& k, const Tensor& wts, Tensor& out,
                           std::int32_t heads, std::int32_t head_dim, float wts_scale,
                           std::int32_t multiprocessor_count, cudaStream_t stream) {
    (void)multiprocessor_count;
    const std::int32_t n = k.ne[1];
    const std::int32_t columns = q.ne[2];
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(q.data) & 15U) == 0) &&
                           ((reinterpret_cast<std::uintptr_t>(k.data) & 15U) == 0);
    if (aligned16 && head_dim == 128 && heads > 0 && heads <= 4) {
        const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>((n + 63) / 64),
                                         static_cast<std::uint32_t>(columns)),
                                    dim3(256), 0, stream};
        CUDA_CHECK(pdl::launch_consumer(cfg, indexer_scores_tc_d128_kernel,
                                        static_cast<const __nv_bfloat16*>(q.data),
                                        static_cast<const __nv_bfloat16*>(k.data),
                                        static_cast<const __nv_bfloat16*>(wts.data), wts_scale,
                                        static_cast<float*>(out.data), heads, n, columns));
        return;
    }
    if (aligned16 && (head_dim & 7) == 0 && static_cast<std::int64_t>(heads) * head_dim <= 8192) {
        constexpr std::int32_t kBlock = 128;
        const std::size_t q_bytes =
            static_cast<std::size_t>(heads) * head_dim * sizeof(__nv_bfloat16);
        const std::size_t smem = q_bytes + static_cast<std::size_t>(heads) * sizeof(float);
        const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>((n + kBlock - 1) / kBlock),
                                         static_cast<std::uint32_t>(columns)),
                                    dim3(kBlock), smem, stream};
        CUDA_CHECK(pdl::launch_consumer(cfg, indexer_scores_tiled_kernel<kBlock>,
                                        static_cast<const __nv_bfloat16*>(q.data),
                                        static_cast<const __nv_bfloat16*>(k.data),
                                        static_cast<const __nv_bfloat16*>(wts.data), wts_scale,
                                        static_cast<float*>(out.data), head_dim, heads, n, columns));
        return;
    }
    constexpr std::int32_t kBlock = 64;
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>((n + kBlock - 1) / kBlock),
                                     static_cast<std::uint32_t>(columns)),
                                dim3(kBlock), 0, stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, indexer_scores_kernel,
                                    static_cast<const __nv_bfloat16*>(q.data),
                                    static_cast<const __nv_bfloat16*>(k.data),
                                    static_cast<const __nv_bfloat16*>(wts.data), wts_scale,
                                    static_cast<float*>(out.data), head_dim, heads, n, columns));
}

}  // namespace infernix::ops::detail
