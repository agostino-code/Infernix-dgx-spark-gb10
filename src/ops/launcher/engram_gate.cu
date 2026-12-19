// infernix::ops - DeepSeek-V4.1 Engram gate launcher (ds41_ref.py Engram.__call__).
#include "ops/launcher/engram_gate.h"

#include "ops/kernel/engram_gate.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void engram_gate_launch(const Tensor& h, const Tensor& kv, const Tensor& q_weight,
                        const Tensor& k_weight, Tensor& out, std::int32_t hc, std::int32_t dim,
                        float eps, std::int32_t multiprocessor_count, cudaStream_t stream) {
    (void)multiprocessor_count;
    const std::int32_t columns = h.ne[1];
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(columns),
                                     static_cast<std::uint32_t>(hc)),
                                dim3(256), 0, stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, engram_gate_kernel,
                                    static_cast<const __nv_bfloat16*>(h.data),
                                    static_cast<const __nv_bfloat16*>(kv.data),
                                    static_cast<const float*>(q_weight.data),
                                    static_cast<const float*>(k_weight.data),
                                    static_cast<__nv_bfloat16*>(out.data), dim, hc, eps));
}

}  // namespace infernix::ops::detail
