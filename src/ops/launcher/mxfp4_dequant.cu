// infernix::ops - OCP MXFP4 stored-matrix decode launcher.
#include "ops/launcher/mxfp4_dequant.h"

#include "ops/kernel/mxfp4_dequant.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void mxfp4_dequant_launch(const Weight& w, Tensor& out, cudaStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(w.n) * (w.k / 32);
    constexpr std::int32_t kThreads = 256;
    const std::uint32_t blocks = static_cast<std::uint32_t>((total + kThreads - 1) / kThreads);
    const pdl::LaunchConfig cfg{dim3(blocks), dim3(kThreads), 0, stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, mxfp4_dequant_kernel,
                                    static_cast<const std::uint8_t*>(w.qdata),
                                    static_cast<const std::uint8_t*>(w.scales),
                                    static_cast<__nv_bfloat16*>(out.data), w.n, w.k));
}

} // namespace infernix::ops::detail
