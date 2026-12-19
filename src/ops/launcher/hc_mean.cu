// infernix::ops - DeepSeek-V4.1 mHC stream mean launcher (the DSpark capture).
#include "ops/launcher/hc_mean.h"

#include "ops/common/math.h"
#include "ops/kernel/hc_mean.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <algorithm>
#include <cstdint>

namespace infernix::ops::detail {

void hc_mean_launch(const Tensor& residual, Tensor& out, std::int32_t hidden, std::int32_t columns,
                    std::int32_t multiprocessor_count, cudaStream_t stream) {
    (void)multiprocessor_count;
    const std::int64_t numel = static_cast<std::int64_t>(hidden) * columns;
    constexpr int kBlock = 256;
    const std::int64_t grid64 = div_up(numel, static_cast<std::int64_t>(kBlock));
    const int grid = static_cast<int>(std::min<std::int64_t>(grid64, 4096));
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(grid)), dim3(kBlock), 0, stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, hc_mean_kernel,
                                    static_cast<const __nv_bfloat16*>(residual.data),
                                    static_cast<float*>(out.data), hidden, numel));
}

}  // namespace infernix::ops::detail
