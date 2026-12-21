// infernix::ops - mHC (multi-head hyper-connection) launchers: finite semantic dispatch over the
// DeepSeek-V4.1 geometry (S = 4, 24 coefficients = 2*S + S*S).
#include "ops/launcher/mhc.h"

#include "ops/kernel/mhc.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

constexpr std::int32_t kMhcBlock = 256;

void mhc_mixes_dispatch(const Tensor& residual, const Tensor& fn, const Tensor& scale,
                        const Tensor& base, Tensor& pre, Tensor& post, Tensor& comb,
                        const Tensor& partial, std::uint32_t streams, float norm_eps, float pre_eps,
                        float post_mult, std::uint32_t sinkhorn_iters, float sinkhorn_eps,
                        cudaStream_t stream) {
    if (streams != 4) {
        throw std::invalid_argument("mhc_mixes: unsupported geometry (only S = 4)");
    }
    const auto* residual_bf16 = static_cast<const __nv_bfloat16*>(residual.data);
    const auto* fn_f32 = static_cast<const float*>(fn.data);
    const auto* scale_f32 = static_cast<const float*>(scale.data);
    const auto* base_f32 = static_cast<const float*>(base.data);
    auto* pre_f32 = static_cast<float*>(pre.data);
    auto* post_f32 = static_cast<float*>(post.data);
    auto* comb_f32 = static_cast<float*>(comb.data);

    const std::int32_t width = residual.ne[0];
    const std::int32_t hidden = width / static_cast<std::int32_t>(streams);
    const std::int32_t columns = residual.ne[1];
    // The dot products are split into a fixed 16 slices per column (one block each): a decode
    // round's few columns then use 16 SMs each, and the fixed slice count keeps the summation
    // order (and so the bits) independent of the column count.
    constexpr std::int32_t split = 16;
    const dim3 grid(static_cast<std::uint32_t>(columns), static_cast<std::uint32_t>(split));
    CUDA_CHECK(pdl::launch_consumer({grid, dim3(kMhcBlock), 0, stream},
                                    mhc_mixes_partial_kernel<4, 24>, residual_bf16, fn_f32,
                                    static_cast<float*>(partial.data), hidden, columns, split));
    CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<std::uint32_t>(columns)), dim3(kMhcBlock), 0, stream},
                                    mhc_mixes_final_kernel<4, 24>, static_cast<const float*>(partial.data),
                                    scale_f32, base_f32, pre_f32, post_f32, comb_f32, hidden, columns,
                                    split, norm_eps, pre_eps, post_mult, sinkhorn_iters, sinkhorn_eps));
}

void mhc_pre_apply_dispatch(const Tensor& residual, const Tensor& pre, Tensor& out,
                            std::uint32_t streams, cudaStream_t stream) {
    if (streams != 4) {
        throw std::invalid_argument("mhc_pre_apply: unsupported geometry (only S = 4)");
    }
    const std::int32_t width = residual.ne[0];
    const std::int32_t hidden = width / static_cast<std::int32_t>(streams);
    const std::int32_t columns = residual.ne[1];
    const std::uint32_t grid_x =
        static_cast<std::uint32_t>((hidden + kMhcBlock - 1) / kMhcBlock);
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(grid_x, static_cast<std::uint32_t>(columns)), dim3(kMhcBlock), 0, stream},
        mhc_pre_apply_kernel, static_cast<const __nv_bfloat16*>(residual.data),
        static_cast<const float*>(pre.data), static_cast<__nv_bfloat16*>(out.data), hidden, columns,
        static_cast<std::int32_t>(streams)));
}

void mhc_post_dispatch(const Tensor& f, const Tensor& residual, const Tensor& post,
                       const Tensor& comb, Tensor& out, std::uint32_t streams,
                       cudaStream_t stream) {
    if (streams != 4) {
        throw std::invalid_argument("mhc_post: unsupported geometry (only S = 4)");
    }
    const std::int32_t width = residual.ne[0];
    const std::int32_t hidden = width / static_cast<std::int32_t>(streams);
    const std::int32_t columns = residual.ne[1];
    const std::uint32_t grid_x =
        static_cast<std::uint32_t>((hidden + kMhcBlock - 1) / kMhcBlock);
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(grid_x, static_cast<std::uint32_t>(columns)), dim3(kMhcBlock), 0, stream},
        mhc_post_kernel, static_cast<const __nv_bfloat16*>(f.data),
        static_cast<const __nv_bfloat16*>(residual.data), static_cast<const float*>(post.data),
        static_cast<const float*>(comb.data), static_cast<__nv_bfloat16*>(out.data), hidden, columns,
        static_cast<std::int32_t>(streams)));
}

}  // namespace

void mhc_mixes_launch(const Tensor& residual, const Tensor& fn, const Tensor& scale,
                      const Tensor& base, Tensor& pre, Tensor& post, Tensor& comb,
                      const Tensor& partial, std::uint32_t streams, float norm_eps, float pre_eps,
                      float post_mult, std::uint32_t sinkhorn_iters, float sinkhorn_eps,
                      std::int32_t multiprocessor_count, cudaStream_t stream) {
    (void)multiprocessor_count;
    mhc_mixes_dispatch(residual, fn, scale, base, pre, post, comb, partial, streams, norm_eps,
                       pre_eps, post_mult, sinkhorn_iters, sinkhorn_eps, stream);
}

void mhc_pre_apply_launch(const Tensor& residual, const Tensor& pre, Tensor& out,
                          std::uint32_t streams, std::int32_t multiprocessor_count,
                          cudaStream_t stream) {
    (void)multiprocessor_count;
    mhc_pre_apply_dispatch(residual, pre, out, streams, stream);
}

void mhc_post_launch(const Tensor& f, const Tensor& residual, const Tensor& post,
                     const Tensor& comb, Tensor& out, std::uint32_t streams,
                     std::int32_t multiprocessor_count, cudaStream_t stream) {
    (void)multiprocessor_count;
    mhc_post_dispatch(f, residual, post, comb, out, streams, stream);
}

}  // namespace infernix::ops::detail
