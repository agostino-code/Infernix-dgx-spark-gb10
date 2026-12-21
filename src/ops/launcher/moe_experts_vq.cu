// infernix::ops - DeepSeek-V4.1 routed-experts VQ launcher: the gate/up kernel per (pair, row
// block), the down kernel per (pair, row block), then the weighted reduce over the top-k slots.

#include "ops/launcher/moe_experts_vq.h"

#include "ops/kernel/moe_experts_vq.cuh"
#include "core/device.h"

#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {
void opt_in_shared() {
    static const bool ok = []() {
        const int bytes = moe_experts_vq_detail::kCodebookBytes;
        return cudaFuncSetAttribute(moe_experts_vq_gateup_kernel<2>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess &&
               cudaFuncSetAttribute(moe_experts_vq_gateup_kernel<4>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess &&
               cudaFuncSetAttribute(moe_experts_vq_down_kernel<4>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess &&
               cudaFuncSetAttribute(moe_experts_vq_down_kernel<8>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
    }();
    if (!ok) {
        throw std::runtime_error("moe_experts_vq: cannot raise the dynamic shared memory limit");
    }
}
}  // namespace

void moe_experts_vq_launch(const Tensor& xq, const Tensor& idx, const Tensor& wt,
                           const Weight& blob, Tensor& out, const Tensor& h, const Tensor& partial,
                           std::int32_t topk, float swiglu_limit, std::int32_t multiprocessor_count,
                           cudaStream_t stream) {
    using namespace moe_experts_vq_detail;
    (void)multiprocessor_count;
    opt_in_shared();
    const int columns = xq.ne[1];
    const int pairs = columns * topk;
    const auto* blob_bytes = static_cast<const unsigned char*>(blob.qdata);
    // Few pairs (a decode round): the small blocks fill the SMs' waves better; many pairs (a
    // prefill): the wide blocks stage the codebook fewer times.
    const bool narrow = pairs <= 16;
    const unsigned rows_gu = static_cast<unsigned>(kWarps * (narrow ? 2 : 4));
    const unsigned rows_dn = static_cast<unsigned>(kWarps * (narrow ? 4 : 8));
    const dim3 gu_grid(static_cast<unsigned>(pairs), (kInter + rows_gu - 1) / rows_gu);
    if (narrow) {
        moe_experts_vq_gateup_kernel<2><<<gu_grid, kThreads, kCodebookBytes, stream>>>(
            static_cast<const __nv_bfloat16*>(xq.data), static_cast<const std::int32_t*>(idx.data),
            static_cast<const float*>(wt.data), blob_bytes, static_cast<__nv_bfloat16*>(h.data), topk,
            pairs, swiglu_limit);
    } else {
        moe_experts_vq_gateup_kernel<4><<<gu_grid, kThreads, kCodebookBytes, stream>>>(
            static_cast<const __nv_bfloat16*>(xq.data), static_cast<const std::int32_t*>(idx.data),
            static_cast<const float*>(wt.data), blob_bytes, static_cast<__nv_bfloat16*>(h.data), topk,
            pairs, swiglu_limit);
    }
    CUDA_CHECK(cudaGetLastError());
    const int quant_blocks = pairs * (kInter / 32);
    moe_experts_vq_quant_kernel<<<(quant_blocks + 255) / 256, 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(h.data), pairs);
    CUDA_CHECK(cudaGetLastError());
    const dim3 dn_grid(static_cast<unsigned>(pairs), (kHidden + rows_dn - 1) / rows_dn);
    if (narrow) {
        moe_experts_vq_down_kernel<4><<<dn_grid, kThreads, kCodebookBytes, stream>>>(
            static_cast<const __nv_bfloat16*>(h.data), static_cast<const std::int32_t*>(idx.data),
            blob_bytes, static_cast<float*>(partial.data), topk, pairs);
    } else {
        moe_experts_vq_down_kernel<8><<<dn_grid, kThreads, kCodebookBytes, stream>>>(
            static_cast<const __nv_bfloat16*>(h.data), static_cast<const std::int32_t*>(idx.data),
            blob_bytes, static_cast<float*>(partial.data), topk, pairs);
    }
    CUDA_CHECK(cudaGetLastError());
    const dim3 rd_grid((kHidden + 255) / 256, static_cast<unsigned>(columns));
    moe_experts_vq_reduce_kernel<<<rd_grid, 256, 0, stream>>>(
        static_cast<const float*>(partial.data), static_cast<__nv_bfloat16*>(out.data), topk,
        columns);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace infernix::ops::detail
