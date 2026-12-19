// infernix::ops - DeepSeek-V4.1 Engram n-gram hash launcher (ds41_ref.py EngramHash.__call__).
#include "ops/launcher/engram_hash.h"

#include "ops/kernel/engram_hash.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void engram_hash_launch(const Tensor& ids, const Tensor& token_map, const Tensor& multipliers,
                        const Tensor& primes, const Tensor& offsets, Tensor& out, std::int32_t layer,
                        std::int32_t orders, std::int32_t heads, std::int32_t layers,
                        std::int64_t pad, std::int32_t multiprocessor_count, cudaStream_t stream) {
    (void)multiprocessor_count;
    const std::int32_t columns = ids.ne[0];
    constexpr std::int32_t kThreads = 128;
    const pdl::LaunchConfig cfg{
        dim3(static_cast<std::uint32_t>((columns + kThreads - 1) / kThreads)), dim3(kThreads), 0,
        stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, engram_hash_kernel,
                                    static_cast<const std::int32_t*>(ids.data),
                                    static_cast<const std::int32_t*>(token_map.data),
                                    static_cast<const std::int64_t*>(multipliers.data),
                                    static_cast<const std::int64_t*>(primes.data),
                                    static_cast<const std::int64_t*>(offsets.data),
                                    static_cast<std::int64_t*>(out.data), columns, layer, orders,
                                    heads, layers, pad));
}

}  // namespace infernix::ops::detail
