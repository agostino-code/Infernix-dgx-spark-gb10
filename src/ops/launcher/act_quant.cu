// infernix::ops - DeepSeek-V4.1 MX8 activation quantization launcher (ds41_ref.py `act_quant`).
#include "ops/launcher/act_quant.h"

#include "ops/kernel/act_quant.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void act_quant_launch(const Tensor& x, Tensor& out, std::int32_t block,
                      std::int32_t multiprocessor_count, cudaStream_t stream) {
    (void)multiprocessor_count;
    const std::int32_t k = x.ne[0];
    const std::int32_t columns = x.ne[1];
    const std::uint32_t groups = static_cast<std::uint32_t>(k / block);
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(groups, static_cast<std::uint32_t>(columns)), dim3(1), 0, stream}, act_quant_kernel,
        static_cast<const __nv_bfloat16*>(x.data), static_cast<__nv_bfloat16*>(out.data), k, columns,
        block));
}

}  // namespace infernix::ops::detail
