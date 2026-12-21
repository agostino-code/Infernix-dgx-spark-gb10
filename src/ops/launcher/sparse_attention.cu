// infernix::ops - DeepSeek-V4.1 sparse MLA attention launcher (ds41_ref.py sparse_attn).
#include "ops/launcher/sparse_attention.h"

#include "ops/kernel/sparse_attention.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void sparse_attention_launch(const Tensor& q, const Tensor& kv, const Tensor& sink,
                             const Tensor& idxs, Tensor& out, float scale,
                             std::int32_t multiprocessor_count, cudaStream_t stream) {
    (void)multiprocessor_count;
    const std::int32_t columns = q.ne[2];
    const std::int32_t n = kv.ne[1];
    const std::int32_t k = idxs.ne[0];
    const std::size_t shared = (static_cast<std::size_t>((k + 1) & ~1) + 512 + 16 * 512) * sizeof(float);
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(columns), 64), dim3(512), shared, stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, sparse_attention_kernel<512, 64>,
                                    static_cast<const __nv_bfloat16*>(q.data),
                                    static_cast<const __nv_bfloat16*>(kv.data),
                                    static_cast<const float*>(sink.data),
                                    static_cast<const std::int32_t*>(idxs.data),
                                    static_cast<__nv_bfloat16*>(out.data), n, columns, k, scale));
}

}  // namespace infernix::ops::detail
