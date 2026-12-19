// infernix::ops - DeepSeek-V4.1 Engram table-row decode launcher (ds41_ref.py Engram.rows).
#include "ops/launcher/engram_lookup.h"

#include "ops/kernel/engram_lookup.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void engram_lookup_launch(const Tensor& ids, const Tensor& codes, const Tensor& scales,
                          Tensor& out, std::int32_t multiprocessor_count, cudaStream_t stream) {
    (void)multiprocessor_count;
    const std::int32_t rows = ids.ne[0];
    const std::int32_t columns = ids.ne[1];
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(rows),
                                     static_cast<std::uint32_t>(columns)),
                                dim3(256), 0, stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, engram_lookup_kernel,
                                    static_cast<const std::int64_t*>(ids.data),
                                    static_cast<const unsigned char*>(codes.data),
                                    static_cast<const unsigned char*>(scales.data),
                                    static_cast<__nv_bfloat16*>(out.data), rows, columns));
}

}  // namespace infernix::ops::detail
