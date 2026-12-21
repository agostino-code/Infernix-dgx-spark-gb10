// infernix::ops - DeepSeek-V4.1 compressed-KV compressor launcher: the projections, then the
// group combination and the feature norm.

#include "ops/launcher/compressor.h"

#include "ops/kernel/compressor.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail {

void compressor_launch(const Tensor& x, const Tensor& wkv, const Tensor* wgate, const Tensor& norm,
                       const Tensor& scratch, Tensor& out, std::int32_t ratio, float eps,
                       std::int32_t multiprocessor_count, cudaStream_t stream) {
    (void)multiprocessor_count;
    const std::int32_t k = x.ne[0];
    const std::int32_t columns = out.ne[1];
    const auto* wg = wgate != nullptr ? static_cast<const __nv_bfloat16*>(wgate->data) : nullptr;
    const dim3 dot_grid(512 / 32, static_cast<std::uint32_t>(columns));
    const dim3 final_grid(static_cast<std::uint32_t>(columns));
    if (ratio == 1) {
        compressor_dot_kernel<1><<<dot_grid, 1024, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(wkv.data), wg,
            static_cast<float*>(scratch.data), k, columns);
        CUDA_CHECK(cudaGetLastError());
        compressor_final_kernel<1><<<final_grid, 512, 0, stream>>>(
            static_cast<const float*>(scratch.data), static_cast<const __nv_bfloat16*>(norm.data),
            static_cast<__nv_bfloat16*>(out.data), columns, eps);
        CUDA_CHECK(cudaGetLastError());
    } else if (ratio == 2) {
        compressor_dot_kernel<2><<<dot_grid, 1024, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(wkv.data), wg,
            static_cast<float*>(scratch.data), k, columns);
        CUDA_CHECK(cudaGetLastError());
        compressor_final_kernel<2><<<final_grid, 512, 0, stream>>>(
            static_cast<const float*>(scratch.data), static_cast<const __nv_bfloat16*>(norm.data),
            static_cast<__nv_bfloat16*>(out.data), columns, eps);
        CUDA_CHECK(cudaGetLastError());
    } else {
        throw std::invalid_argument("compressor: ratio must be 1 or 2");
    }
}

}  // namespace infernix::ops::detail
