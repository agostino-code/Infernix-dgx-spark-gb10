// infernix::ops - DeepSeek-V4.1 interleaved RoPE launcher (ds41_ref.py freqs_cis + rope_).
#include "ops/launcher/rope_interleaved.h"

#include "ops/kernel/rope_interleaved.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void rope_interleaved_launch(const Tensor& positions, Tensor& x, std::int32_t head_dim,
                             std::int32_t heads, std::int32_t rotary_dim, float theta,
                             float factor, std::int32_t original_max_positions, float beta_fast,
                             float beta_slow, bool inverse, std::int32_t multiprocessor_count,
                             cudaStream_t stream) {
    (void)multiprocessor_count;
    const std::int32_t columns = x.ne[2];
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(columns),
                                     static_cast<std::uint32_t>(rotary_dim / 2)),
                                dim3(32), 0, stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, rope_interleaved_kernel,
                                    static_cast<__nv_bfloat16*>(x.data),
                                    static_cast<const std::int32_t*>(positions.data), head_dim,
                                    heads, rotary_dim, columns, theta, factor,
                                    original_max_positions, beta_fast, beta_slow, inverse));
}

}  // namespace infernix::ops::detail
