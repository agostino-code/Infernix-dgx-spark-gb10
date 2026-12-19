// infernix::ops - NemoChonk DSA sparse MQA attention launcher.
#include "ops/launcher/dsa_attention.h"

#include "ops/kernel/dsa_attention.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void dsa_attention_launch(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& idx,
                          Tensor& out, float scale, cudaStream_t stream) {
    constexpr std::int32_t kThreads = 256;
    const std::int32_t d = q.ne[0], heads = q.ne[1], tokens = q.ne[2];
    const std::int32_t n = k.ne[1], topk = idx.ne[0];
    const std::size_t smem = static_cast<std::size_t>(topk) * sizeof(float);
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(tokens), static_cast<std::uint32_t>(heads)),
                                dim3(kThreads), smem, stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, dsa_attention_kernel<kThreads>,
                                    static_cast<const __nv_bfloat16*>(q.data),
                                    static_cast<const __nv_bfloat16*>(k.data),
                                    static_cast<const __nv_bfloat16*>(v.data),
                                    static_cast<const std::int32_t*>(idx.data),
                                    static_cast<__nv_bfloat16*>(out.data), d, heads, tokens, n, topk,
                                    scale));
}

} // namespace infernix::ops::detail
