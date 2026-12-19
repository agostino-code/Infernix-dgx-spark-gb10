// infernix::ops - DeepSeek-V4.1 FP4 activation quantize/dequantize launcher (ds41_ref.py fp4_quant).
#include "ops/launcher/fp4_quant.h"

#include "ops/kernel/fp4_quant.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void fp4_quant_launch(const Tensor& x, Tensor& out, std::int32_t block, bool e4m3_scale,
                      std::int32_t multiprocessor_count, cudaStream_t stream) {
    (void)multiprocessor_count;
    const std::int32_t k = x.ne[0];
    const std::int32_t columns = x.ne[1];
    const std::uint32_t groups = static_cast<std::uint32_t>(k / block);
    const pdl::LaunchConfig cfg{dim3(groups, static_cast<std::uint32_t>(columns)), dim3(1), 0, stream};
    if (e4m3_scale) {
        CUDA_CHECK(pdl::launch_consumer(cfg, fp4_quant_kernel<true>,
                                        static_cast<const __nv_bfloat16*>(x.data),
                                        static_cast<__nv_bfloat16*>(out.data), k, columns, block));
        return;
    }
    CUDA_CHECK(pdl::launch_consumer(cfg, fp4_quant_kernel<false>,
                                    static_cast<const __nv_bfloat16*>(x.data),
                                    static_cast<__nv_bfloat16*>(out.data), k, columns, block));
}

}  // namespace infernix::ops::detail
