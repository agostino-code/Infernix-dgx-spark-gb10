// infernix::ops - DeepSeek-V4.1 indexer top-k selection launcher (ds41_ref.py Layer.indexer).
#include "ops/launcher/indexer_topk.h"

#include "ops/kernel/indexer_topk.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void indexer_topk_launch(const Tensor& scores, const Tensor& lens, const Tensor* blocks,
                         Tensor& out, std::int32_t topk, std::int32_t offset,
                         std::int32_t multiprocessor_count, cudaStream_t stream) {
    (void)multiprocessor_count;
    const std::int32_t clen = scores.ne[0];
    const std::int32_t columns = scores.ne[1];
    const std::int32_t nb = (clen + 7) / 8;
    const std::uint8_t* blk = blocks != nullptr ? static_cast<const std::uint8_t*>(blocks->data) : nullptr;
    const std::size_t shared = static_cast<std::size_t>(topk) * sizeof(std::int32_t);
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(columns)), dim3(128), shared, stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, indexer_topk_kernel,
                                    static_cast<const float*>(scores.data),
                                    static_cast<const std::int32_t*>(lens.data), blk,
                                    static_cast<std::int32_t*>(out.data), clen, columns, topk,
                                    offset, nb));
}

}  // namespace infernix::ops::detail
