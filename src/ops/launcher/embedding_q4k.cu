// infernix::ops - DeepSeek-V4.1 Q4_K token-embedding launcher.
#include "ops/launcher/embedding_q4k.h"

#include "ops/kernel/embedding_q4k.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void embedding_q4k_launch(const Tensor& ids, const Weight& table, Tensor& out,
                          std::int32_t multiprocessor_count, cudaStream_t stream) {
    (void)multiprocessor_count;
    const std::int32_t columns = ids.ne[0];
    const std::int32_t dim = table.k;
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(columns)), dim3(128), 0, stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, embedding_q4k_kernel,
                                    static_cast<const std::int32_t*>(ids.data),
                                    static_cast<const unsigned char*>(table.qdata),
                                    static_cast<__nv_bfloat16*>(out.data), dim, columns));
}

}  // namespace infernix::ops::detail
