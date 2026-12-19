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
