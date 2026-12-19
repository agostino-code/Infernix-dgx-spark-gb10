// infernix::ops - DeepSeek-V4.1 sliding-window index generation launcher (ds41_ref.py
// window_idxs).
#include "ops/launcher/window_indices.h"

#include "ops/kernel/window_indices.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void window_indices_launch(const Tensor& positions, Tensor& out, std::int32_t window,
                           std::int32_t multiprocessor_count, cudaStream_t stream) {
    (void)multiprocessor_count;
    const std::int32_t columns = positions.ne[0];
    constexpr std::int32_t kThreads = 128;
    const pdl::LaunchConfig cfg{
        dim3(static_cast<std::uint32_t>((window + kThreads - 1) / kThreads),
             static_cast<std::uint32_t>(columns)),
        dim3(kThreads), 0, stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, window_indices_kernel,
                                    static_cast<const std::int32_t*>(positions.data),
                                    static_cast<std::int32_t*>(out.data), window, columns));
}

}  // namespace infernix::ops::detail
