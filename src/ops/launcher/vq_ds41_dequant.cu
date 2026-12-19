// infernix::ops - DeepSeek-V4.1 DQVL v3 expert-matrix decode launcher (tools/artifact/codecs/
// vq_ds41.py).
#include "ops/launcher/vq_ds41_dequant.h"

#include "ops/kernel/vq_ds41_dequant.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void vq_ds41_dequant_launch(const Weight& blob, Tensor& out, std::int32_t expert,
                            std::int32_t matrix, std::int32_t experts, std::int32_t rows,
                            std::int32_t cols, std::int32_t multiprocessor_count,
                            cudaStream_t stream) {
    (void)multiprocessor_count;
    (void)experts;
    const std::int64_t total = static_cast<std::int64_t>(rows) * (cols / 8);
    constexpr std::int32_t kThreads = 256;
    const std::uint32_t blocks =
        static_cast<std::uint32_t>((total + kThreads - 1) / kThreads);
    const pdl::LaunchConfig cfg{dim3(blocks), dim3(kThreads), 0, stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, vq_ds41_dequant_kernel,
                                    static_cast<const unsigned char*>(blob.qdata),
                                    static_cast<__nv_bfloat16*>(out.data), expert, matrix, rows,
                                    cols));
}

}  // namespace infernix::ops::detail
