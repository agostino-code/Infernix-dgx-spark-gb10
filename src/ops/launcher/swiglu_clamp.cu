// infernix::ops - DeepSeek-V4.1 clamped SwiGLU launcher (ds41_ref.py Layer.moe).
#include "ops/launcher/swiglu_clamp.h"

#include "ops/kernel/swiglu_clamp.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void swiglu_clamp_launch(const Tensor& gate, const Tensor& up, Tensor& out, float limit,
                         std::int32_t multiprocessor_count, cudaStream_t stream) {
    (void)multiprocessor_count;
    const std::int64_t n = gate.numel();
    constexpr std::int32_t kThreads = 256;
    const std::uint32_t blocks = static_cast<std::uint32_t>((n + kThreads - 1) / kThreads);
    const pdl::LaunchConfig cfg{dim3(blocks), dim3(kThreads), 0, stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, swiglu_clamp_kernel,
                                    static_cast<const __nv_bfloat16*>(gate.data),
                                    static_cast<const __nv_bfloat16*>(up.data),
                                    static_cast<__nv_bfloat16*>(out.data), n, limit));
}

}  // namespace infernix::ops::detail
